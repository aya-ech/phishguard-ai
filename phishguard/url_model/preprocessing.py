"""Nettoyage, partitionnement par domaine et standardisation des URL.

Les URL sont uniquement analysées comme des chaînes locales. Le CSV brut et la
matrice de phase 03 restent inchangés. Aucun accès HTTP ou DNS n'est effectué.
"""

from __future__ import annotations

from hashlib import sha256
from ipaddress import ip_address
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.preprocessing import StandardScaler

from phishguard.url_model.feature_extraction import (
    FEATURE_NAMES, PSL_PATH, _PSL, _parse, extract_features,
)

SEED = 42
SPLITS = ("train", "val", "test")
TARGETS = np.array((0.70, 0.15, 0.15), dtype=np.float64)
EXPECTED_CSV_SHA256 = "a236549cd369cd80bd478ff8e1779cbf44c58d5c3f79f7a51a1adbed7d06d1c6"


def file_sha256(path: Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_and_verify(csv_path: Path, features_path: Path):
    """Contrôle l'empreinte, les dimensions et l'alignement ligne à ligne."""
    csv_sha = file_sha256(csv_path)
    if csv_sha != EXPECTED_CSV_SHA256:
        raise ValueError("L'empreinte du CSV original ne correspond pas à la phase 03")
    frame = pd.read_csv(csv_path, usecols=["URL", "label"])
    with np.load(features_path, allow_pickle=False) as archive:
        matrix = archive["features"]
        original_labels = archive["labels_original"]
        row_ids = archive["row_index"]
        names = tuple(archive["feature_names"].tolist())
        stored_sha = str(archive["csv_sha256"])
        stored_psl_sha = str(archive["psl_sha256"])
    if (len(frame) != len(matrix) or matrix.shape[1] != len(FEATURE_NAMES)
            or matrix.dtype != np.float32 or names != FEATURE_NAMES
            or not np.array_equal(row_ids, np.arange(len(frame)))
            or not np.array_equal(original_labels, frame["label"].to_numpy())
            or stored_sha != csv_sha or stored_psl_sha != file_sha256(PSL_PATH)):
        raise ValueError("Matrice intermédiaire non alignée avec le CSV ou la PSL")
    if frame["URL"].isna().any() or frame["label"].isna().any():
        raise ValueError("URL ou label manquant")
    if not set(frame["label"].unique()).issubset({0, 1}):
        raise ValueError("Labels originaux inattendus")
    if not np.isfinite(matrix).all():
        raise ValueError("NaN ou infini dans les caractéristiques")
    # Le contrôle de quelques lignes indépendantes détecte une matrice décalée.
    for index in sorted({0, len(frame) // 2, len(frame) - 1, *np.random.default_rng(SEED).integers(0, len(frame), 20)}):
        expected = np.asarray(tuple(extract_features(frame.at[index, "URL"]).values()), dtype=np.float32)
        if not np.array_equal(matrix[index], expected):
            raise ValueError(f"Caractéristiques mal alignées à la ligne {index}")
    return frame, matrix, row_ids, csv_sha


def convert_labels(original: np.ndarray) -> np.ndarray:
    """UCI 0=phishing/1=légitime -> PhishGuard 1=phishing/0=légitime."""
    array = np.asarray(original)
    if not np.isin(array, [0, 1]).all():
        raise ValueError("Labels hors de {0,1}")
    result = (1 - array).astype(np.int8)
    assert np.array_equal(result[array == 0], np.ones((array == 0).sum(), dtype=np.int8))
    assert np.array_equal(result[array == 1], np.zeros((array == 1).sum(), dtype=np.int8))
    return result


def clean_copy(frame: pd.DataFrame, matrix: np.ndarray, row_ids: np.ndarray):
    """Retient la première occurrence d'une URL/étiquette, exclut tout conflit."""
    if len(frame) != len(matrix) or len(frame) != len(row_ids):
        raise ValueError("Longueurs non alignées")
    conflicts = frame.groupby("URL", sort=False)["label"].transform("nunique").gt(1).to_numpy()
    repeated = frame.duplicated(subset=["URL", "label"]).to_numpy() & ~conflicts
    keep = ~conflicts & ~repeated
    cleaned = frame.loc[keep].copy().reset_index(drop=True)
    cleaned.insert(0, "row_index", np.asarray(row_ids)[keep].astype(np.int32))
    cleaned["label"] = convert_labels(cleaned["label"].to_numpy())
    output = np.asarray(matrix[keep], dtype=np.float32)
    if not np.isfinite(output).all():
        raise ValueError("NaN ou infini après nettoyage")
    return cleaned, output, {"duplicate_rows_removed": int(repeated.sum()),
                             "conflicting_urls": int(frame.loc[conflicts, "URL"].nunique()),
                             "conflicting_rows_excluded": int(conflicts.sum())}


def registrable_domain_group(url: str) -> str:
    """PSL locale avec suffixes privés ; IP et suffixes inconnus sont isolés."""
    _, host, is_ip = _parse(url)
    if is_ip:
        return "ip:" + ip_address(host).compressed
    # IDNA canonise la clé de groupe uniquement ; l'URL source reste intacte.
    try:
        canonical = host.encode("idna").decode("ascii").lower()
    except UnicodeError:
        canonical = host
    extracted = _PSL(canonical)
    if extracted.suffix and extracted.domain:
        return "psl:" + extracted.domain + "." + extracted.suffix
    return "unknown:" + canonical


def assign_group_splits(groups: np.ndarray, labels: np.ndarray, seed: int = SEED) -> np.ndarray:
    """Glouton déterministe par taille de groupe, équilibrant taille et classes.

    Les groupes les plus grands sont placés en premier ; l'ordre des égalités est
    permuté par ``seed``. À chaque étape, on minimise la variation de l'écart
    quadratique global aux cibles (total, légitimes, phishing). Aucun X n'intervient.
    """
    table = pd.DataFrame({"group": groups, "label": labels})
    counts = table.groupby("group", sort=False)["label"].agg(["count", "sum"])
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(counts))
    order = order[np.argsort(-counts["count"].to_numpy()[order], kind="stable")]
    total = np.array([len(labels), (labels == 0).sum(), (labels == 1).sum()], dtype=np.float64)
    targets = TARGETS[:, None] * total[None, :]
    filled = np.zeros((3, 3), dtype=np.float64)
    assignments = np.empty(len(counts), dtype=np.int8)
    values = counts[["count", "sum"]].to_numpy()
    for index in order:
        n, phishing = values[index]
        add = np.array((n, n - phishing, phishing), dtype=np.float64)
        score = np.sum((filled + add - targets) ** 2 / targets, axis=1)
        score -= np.sum((filled - targets) ** 2 / targets, axis=1)
        choice = int(np.argmin(score))
        filled[choice] += add
        assignments[index] = choice
    mapping = pd.Series(assignments, index=counts.index)
    return mapping.loc[groups].to_numpy(dtype=np.int8)


def preprocess_splits(matrix: np.ndarray, split_codes: np.ndarray):
    train = np.asarray(matrix[split_codes == 0], dtype=np.float32)
    scaler = StandardScaler().fit(train)
    transformed = [scaler.transform(matrix[split_codes == code]).astype(np.float32) for code in range(3)]
    if any(not np.isfinite(x).all() for x in transformed):
        raise ValueError("NaN ou infini après standardisation")
    return scaler, transformed


def transform_url(url: str, scaler: StandardScaler, feature_names=FEATURE_NAMES) -> np.ndarray:
    """Prétraitement d'une URL pour l'inférence, avec le même ordre de colonnes."""
    if tuple(feature_names) != FEATURE_NAMES or scaler.n_features_in_ != len(FEATURE_NAMES):
        raise ValueError("Ordre ou nombre de caractéristiques incompatible")
    row = np.asarray([tuple(extract_features(url).values())], dtype=np.float32)
    return scaler.transform(row).astype(np.float32)


def run_pipeline(csv_path: Path, features_path: Path, output_dir: Path, model_dir: Path):
    """Produit les trois matrices et un manifeste local reproductible."""
    output_dir, model_dir = Path(output_dir), Path(model_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    raw, matrix, row_ids, csv_sha = load_and_verify(csv_path, features_path)
    cleaned, matrix, cleaning = clean_copy(raw, matrix, row_ids)
    groups = np.asarray([registrable_domain_group(url) for url in cleaned["URL"]], dtype=str)
    labels = cleaned["label"].to_numpy(dtype=np.int8)
    split_codes = assign_group_splits(groups, labels)
    assert np.array_equal(split_codes, assign_group_splits(groups, labels))
    scaler, transformed = preprocess_splits(matrix, split_codes)
    split_info = {}
    for code, name in enumerate(SPLITS):
        mask = split_codes == code
        if set(np.unique(labels[mask])) != {0, 1}:
            raise ValueError(f"Une classe absente de {name}")
        np.savez_compressed(output_dir / f"{name}.npz", X=transformed[code],
                            y=labels[mask], row_index=cleaned.loc[mask, "row_index"].to_numpy(dtype=np.int32))
        split_info[name] = {"rows": int(mask.sum()), "groups": int(np.unique(groups[mask]).size),
                            "legitimate": int((labels[mask] == 0).sum()),
                            "phishing": int((labels[mask] == 1).sum()),
                            "share": float(mask.mean()),
                            "phishing_share": float(labels[mask].mean())}
    group_sets = [set(groups[split_codes == code]) for code in range(3)]
    url_sets = [set(cleaned.loc[split_codes == code, "URL"]) for code in range(3)]
    if any(group_sets[i] & group_sets[j] or url_sets[i] & url_sets[j]
           for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("Fuite entre partitions")
    manifest = pd.DataFrame({"row_index": cleaned["row_index"], "group": groups,
                             "label": labels, "split": np.asarray(SPLITS)[split_codes]})
    manifest_path = output_dir / "split_manifest.csv.gz"
    manifest.to_csv(manifest_path, index=False, compression={"method": "gzip", "mtime": 0})
    joblib.dump(scaler, model_dir / "url_standard_scaler.joblib")
    metadata = {"feature_names": list(FEATURE_NAMES), "feature_count": len(FEATURE_NAMES),
                "dtype": "float32", "label_convention": {"0": "legitimate", "1": "phishing"},
                "csv_sha256": csv_sha, "psl_sha256": file_sha256(PSL_PATH),
                "sklearn_version": sklearn.__version__, "seed": SEED,
                "scaler_fit_rows": split_info["train"]["rows"],
                "split_algorithm": "largest-group-first global weighted squared target deviation",
                "target_shares": dict(zip(SPLITS, TARGETS.tolist(), strict=True)),
                "manifest_sha256": file_sha256(manifest_path)}
    (model_dir / "feature_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    summary = {"raw_rows": len(raw), "clean_rows": len(cleaned), **cleaning,
               "raw_classes_original": {"phishing_0": int((raw.label == 0).sum()),
                                        "legitimate_1": int((raw.label == 1).sum())},
               "clean_classes": {"legitimate_0": int((labels == 0).sum()),
                                 "phishing_1": int((labels == 1).sum())},
               "unique_groups": int(np.unique(groups).size),
               "mixed_label_groups": int(manifest.groupby("group").label.nunique().gt(1).sum()),
               "group_type_counts": {prefix: int(len({g for g in groups if g.startswith(prefix)}))
                                     for prefix in ("psl:", "ip:", "unknown:")},
               "splits": split_info, "shared_groups": 0, "shared_urls": 0,
               "csv_sha256": csv_sha, "psl_sha256": metadata["psl_sha256"],
               "seed": SEED, "target_shares": metadata["target_shares"],
               "manifest_sha256": metadata["manifest_sha256"],
               "scaler_train_mean": scaler.mean_.tolist(),
               "scaler_train_scale": scaler.scale_.tolist(),
               "scaler_train_feature_mean_after": transformed[0].mean(axis=0).tolist(),
               "scaler_train_feature_std_after": transformed[0].std(axis=0).tolist()}
    (output_dir / "split_manifest_metadata.json").write_text(json.dumps({**metadata, "splits": split_info}, indent=2) + "\n")
    return summary, cleaned, matrix, split_codes, transformed, scaler
