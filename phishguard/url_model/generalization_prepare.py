"""Prépare l'expérience URL v2 sans lire les labels du holdout externe."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit, urlunsplit

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.preprocessing import StandardScaler

from phishguard.url_model.feature_extraction import (
    FEATURE_NAMES, PSL_PATH, extract_features, validate_url,
)
from phishguard.url_model.preprocessing import file_sha256, registrable_domain_group


ROOT = Path(__file__).resolve().parents[2]
PHI_PATH = ROOT / "data/raw/urls/PhiUSIIL_Phishing_URL_Dataset.csv"
LEGIT_PATH = ROOT / "data/raw/urls/legitphish_v2_url_features_extracted1.csv"
HOLDOUT_PATH = ROOT / "data/raw/urls/holdout/Dataset.csv"
PROCESSED = ROOT / "data/processed/urls/v2"
MODELS = ROOT / "models/url/v2"
REPORTS = ROOT / "reports/url/v2"
SPLITS = ("train", "val", "test")
SHARES = np.array([0.70, 0.15, 0.15], dtype=np.float64)
SEED = 42
EXPECTED_HOLDOUT_SHA256 = "d68b3cd0648dcf9c775347416ad1a8995e8a025921fbe3871ca6158d4db3c3a1"
EXPECTED_PHI_SHA256 = "a236549cd369cd80bd478ff8e1779cbf44c58d5c3f79f7a51a1adbed7d06d1c6"
EXPECTED_LEGIT_SHA256 = "8685e7901c3b4e73eb43c106cb166cc932dd14f76960a032c713c2c32f09dbcd"


def canonical_url(url: str) -> str:
    """Clé de déduplication; l'entrée du modèle garde la chaîne d'origine."""
    validate_url(url)
    parts = urlsplit(url)
    host = parts.hostname.encode("idna").decode("ascii").lower().rstrip(".")
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    port = parts.port
    netloc = host
    if port is not None and not ((parts.scheme.lower() == "http" and port == 80)
                             or (parts.scheme.lower() == "https" and port == 443)):
        netloc += f":{port}"
    if "@" in parts.netloc:
        netloc = parts.netloc.rsplit("@", 1)[0] + "@" + netloc
    return urlunsplit((parts.scheme.lower(), netloc, parts.path, parts.query, ""))


def url_keys(url: object) -> tuple[str | None, str | None]:
    if not isinstance(url, str):
        return None, None
    try:
        return canonical_url(url), registrable_domain_group(url)
    except (TypeError, ValueError, UnicodeError):
        return None, None


def _keys(urls: pd.Series) -> tuple[pd.Series, pd.Series]:
    canonical: list[str | None] = []
    groups: list[str | None] = []
    for url in urls:
        key, group = url_keys(url)
        canonical.append(key)
        groups.append(group)
    return pd.Series(canonical, index=urls.index, dtype="string"), pd.Series(groups, index=urls.index, dtype="string")


def _source_frames() -> tuple[pd.DataFrame, dict]:
    phi = pd.read_csv(PHI_PATH, usecols=["URL", "label"], dtype={"URL": "string"})
    legit = pd.read_csv(LEGIT_PATH, usecols=["URL", "ClassLabel"], dtype={"URL": "string"})
    info = {"phi_rows": len(phi), "legitphish_rows": len(legit)}
    parts = []
    for source, frame, label_col, bit in (("PhiUSIIL", phi, "label", 1),
                                           ("LegitPhish", legit, "ClassLabel", 2)):
        labels = pd.to_numeric(frame[label_col], errors="coerce")
        valid_label = labels.isin([0, 1])
        info[f"{source}_missing_or_invalid_labels"] = int((~valid_label).sum())
        part = pd.DataFrame({"url": frame.loc[valid_label, "URL"].to_numpy(),
                             "label": (1 - labels.loc[valid_label]).astype(np.int8).to_numpy(),
                             "source_mask": np.full(int(valid_label.sum()), bit, dtype=np.uint8),
                             "source_row_id": frame.index[valid_label].to_numpy(dtype=np.int32)})
        parts.append(part)
    return pd.concat(parts, ignore_index=True), info


def _assign_groups(groups: np.ndarray, labels: np.ndarray, source_mask: np.ndarray) -> np.ndarray:
    """Répartition déterministe de groupes, équilibrant classes et sources."""
    names, inverse = np.unique(groups, return_inverse=True)
    n = len(names)
    cols = [np.ones(len(labels), dtype=np.int8), (labels == 0), (labels == 1),
            ((source_mask & 1) != 0) & (labels == 0),
            ((source_mask & 1) != 0) & (labels == 1),
            ((source_mask & 2) != 0) & (labels == 0),
            ((source_mask & 2) != 0) & (labels == 1)]
    counts = np.column_stack([np.bincount(inverse, weights=col, minlength=n) for col in cols])
    totals = counts.sum(axis=0)
    if np.any(totals == 0):
        raise ValueError("Une source/classe est absente du corpus nettoyé")
    targets = SHARES[:, None] * totals
    filled = np.zeros_like(targets)
    rng = np.random.default_rng(SEED)
    order = rng.permutation(n)
    order = order[np.argsort(-counts[order, 0], kind="stable")]
    assigned = np.empty(n, dtype=np.int8)
    for index in order:
        add = counts[index]
        delta = np.sum(((filled + add - targets) ** 2 - (filled - targets) ** 2) / targets, axis=1)
        choice = int(np.argmin(delta))
        assigned[index] = choice
        filled[choice] += add
    return assigned[inverse]


def prepare() -> dict:
    started = perf_counter()
    paths = {"phi": PHI_PATH, "legitphish": LEGIT_PATH, "holdout": HOLDOUT_PATH,
             "psl": PSL_PATH}
    fingerprints = {key: file_sha256(path) for key, path in paths.items()}
    for key, expected in (("phi", EXPECTED_PHI_SHA256),
                          ("legitphish", EXPECTED_LEGIT_SHA256),
                          ("holdout", EXPECTED_HOLDOUT_SHA256)):
        if fingerprints[key] != expected:
            raise ValueError(f"Empreinte {key} différente de la source gelée")
    # La sélection usecols interdit de charger les valeurs de label du holdout.
    holdout = pd.read_csv(HOLDOUT_PATH, usecols=["url"], dtype={"url": "string"})
    if len(holdout) != 116_600 or holdout["url"].isna().any():
        raise ValueError("Structure du holdout incompatible avec la version candidate")
    holdout_key, holdout_group = _keys(holdout["url"])
    invalid_holdout = holdout_key.isna() | holdout_group.isna()
    holdout_keys = set(holdout_key.dropna().astype(str))
    holdout_groups = set(holdout_group.dropna().astype(str))
    holdout_audit = {
        "rows": len(holdout), "exact_unique_urls": int(holdout["url"].nunique()),
        "canonical_unique_urls": len(holdout_keys), "unique_groups": len(holdout_groups),
        "invalid_url_rows": int(invalid_holdout.sum()),
        "label_values_read": False, "sha256": fingerprints["holdout"],
        "phase12_rule": "exclude every conflicting canonical URL; retain first occurrence of same-label duplicates",
    }
    del holdout

    development, source_info = _source_frames()
    development["canonical_url"], development["group"] = _keys(development["url"])
    invalid = development["canonical_url"].isna() | development["group"].isna()
    dev_valid = development.loc[~invalid].copy()
    overlap_url = dev_valid["canonical_url"].isin(holdout_keys)
    overlap_group = dev_valid["group"].isin(holdout_groups)
    overlap = overlap_url | overlap_group
    overlap_info = {
        "development_invalid_url_rows": int(invalid.sum()),
        "development_overlap_url_rows": int(overlap_url.sum()),
        "development_overlap_group_rows": int(overlap_group.sum()),
        "development_overlap_union_rows": int(overlap.sum()),
        "development_unique_url_overlap": int(dev_valid.loc[overlap_url, "canonical_url"].nunique()),
        "development_unique_group_overlap": int(dev_valid.loc[overlap_group, "group"].nunique()),
    }
    development = dev_valid.loc[~overlap].copy()
    del dev_valid, holdout_key, holdout_group, holdout_keys, holdout_groups
    if development["canonical_url"].isna().any() or development["group"].isna().any():
        raise AssertionError("Clé absente après validation")

    # Les conflits sont exclus avant la déduplication; un même URL ne reçoit jamais un label arbitraire.
    group_label_count = development.groupby("canonical_url", sort=False)["label"].transform("nunique")
    conflicts = group_label_count > 1
    conflict_info = {"conflicting_canonical_urls": int(development.loc[conflicts, "canonical_url"].nunique()),
                     "conflicting_rows_excluded": int(conflicts.sum())}
    development = development.loc[~conflicts].copy()
    source_min = development.groupby("canonical_url", sort=False)["source_mask"].transform("min")
    source_max = development.groupby("canonical_url", sort=False)["source_mask"].transform("max")
    development["source_mask"] = np.where(source_min == source_max, source_min,
                                           source_min + source_max).astype(np.uint8)
    duplicated = development.duplicated("canonical_url")
    duplicate_rows_removed = int(duplicated.sum())
    development = development.loc[~duplicated].reset_index(drop=True)
    if development.empty:
        raise ValueError("Corpus de développement vide après exclusions")
    if development["canonical_url"].duplicated().any():
        raise AssertionError("Déduplication incomplète")

    labels = development["label"].to_numpy(dtype=np.int8)
    masks = development["source_mask"].to_numpy(dtype=np.uint8)
    groups = development["group"].astype(str).to_numpy()
    split_codes = _assign_groups(groups, labels, masks)
    if not np.array_equal(split_codes, _assign_groups(groups, labels, masks)):
        raise AssertionError("Partitionnement non reproductible")
    split_sets = [set(groups[split_codes == i]) for i in range(3)]
    if any(split_sets[i] & split_sets[j] for i in range(3) for j in range(i+1, 3)):
        raise AssertionError("Domaines communs entre partitions")
    for code in range(3):
        mask = split_codes == code
        for source_bit in (1, 2):
            for label in (0, 1):
                if np.count_nonzero(mask & ((masks & source_bit) != 0) & (labels == label)) < 30:
                    raise ValueError(f"Source/classe insuffisante dans {SPLITS[code]}")

    matrix = np.empty((len(development), len(FEATURE_NAMES)), dtype=np.float32)
    for index, url in enumerate(development["url"]):
        matrix[index] = tuple(extract_features(url).values())
        if index and index % 50_000 == 0:
            print(f"features: {index}/{len(development)}", flush=True)
    if not np.isfinite(matrix).all():
        raise ValueError("Features non finies")
    scaler = StandardScaler().fit(matrix[split_codes == 0])
    PROCESSED.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    split_info = {}
    for code, name in enumerate(SPLITS):
        select = split_codes == code
        transformed = scaler.transform(matrix[select]).astype(np.float32)
        if not np.isfinite(transformed).all():
            raise ValueError(f"Partition {name} non finie")
        np.savez_compressed(PROCESSED / f"{name}.npz", X=transformed, y=labels[select],
                            source_mask=masks[select], row_index=np.flatnonzero(select).astype(np.int32))
        split_info[name] = {
            "rows": int(select.sum()), "groups": len(split_sets[code]),
            "legitimate": int(np.count_nonzero(select & (labels == 0))),
            "phishing": int(np.count_nonzero(select & (labels == 1))),
            "phi_rows": int(np.count_nonzero(select & ((masks & 1) != 0))),
            "legitphish_rows": int(np.count_nonzero(select & ((masks & 2) != 0))),
            "both_sources_rows": int(np.count_nonzero(select & (masks == 3))),
            "source_class": {
                f"{source}_{label}": int(np.count_nonzero(select & ((masks & bit) != 0) & (labels == label)))
                for source, bit in (("phi", 1), ("legitphish", 2)) for label in (0, 1)
            },
        }
    manifest = development[["url", "canonical_url", "group", "label", "source_mask", "source_row_id"]].copy()
    manifest["split"] = np.asarray(SPLITS)[split_codes]
    manifest.to_csv(PROCESSED / "manifest.csv.gz", index=False,
                    compression={"method": "gzip", "mtime": 0})
    joblib.dump(scaler, MODELS / "scaler.joblib")
    file_hashes = {name: file_sha256(PROCESSED / f"{name}.npz") for name in SPLITS}
    file_hashes["manifest"] = file_sha256(PROCESSED / "manifest.csv.gz")
    file_hashes["scaler"] = file_sha256(MODELS / "scaler.joblib")
    summary = {
        "experiment": "url_generalization_v2", "seed": SEED, "target_shares": dict(zip(SPLITS, SHARES.tolist())),
        "feature_names": list(FEATURE_NAMES), "feature_count": len(FEATURE_NAMES),
        "label_convention": {"0": "legitimate", "1": "phishing"},
        "source_mask": {"1": "PhiUSIIL", "2": "LegitPhish", "3": "both"},
        "source_fingerprints": fingerprints, "holdout": holdout_audit,
        "sources": source_info, "exclusions": {**overlap_info, **conflict_info,
                                         "same_label_duplicate_rows_removed": duplicate_rows_removed},
        "clean_rows": len(development), "unique_groups": int(np.unique(groups).size),
        "splits": split_info, "artifact_fingerprints": file_hashes,
        "scaler_fit_rows": split_info["train"]["rows"],
        "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist(),
        "versions": {"numpy": np.__version__, "pandas": pd.__version__,
                     "sklearn": sklearn.__version__},
        "seconds": perf_counter() - started,
    }
    (REPORTS / "10_preparation.json").write_text(json.dumps(summary, indent=2) + "\n")
    if any(file_sha256(path) != fingerprints[key] for key, path in paths.items()):
        raise ValueError("Une source brute a changé pendant la préparation")
    return summary


if __name__ == "__main__":
    result = prepare()
    print(json.dumps({"clean_rows": result["clean_rows"], "splits": result["splits"],
                      "seconds": result["seconds"]}, indent=2))
