"""Diagnostic reproductible des écarts de domaine et des représentations.

Lit les artefacts figés et écrit un rapport JSON. N'entraîne pas de modèle,
n'ajuste pas le scaler/seuil et n'effectue aucune requête réseau.
"""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score

from phishguard.url_model.error_analysis import verify_frozen
from phishguard.url_model.external_evaluation import prepare_external
from phishguard.url_model.feature_extraction import FEATURE_NAMES, extract_features_batch, validate_url


SELECTED = ("is_https", "slash_count", "subdomain_count", "url_length",
            "hostname_length", "url_entropy", "path_length", "has_ip")


def _distribution(matrix: np.ndarray, labels: np.ndarray) -> dict:
    indexes = [FEATURE_NAMES.index(name) for name in SELECTED]
    result = {}
    for label, name in ((0, "legitimate"), (1, "phishing")):
        rows = matrix[labels == label][:, indexes]
        result[name] = {"count": int(len(rows)), "mean": dict(zip(SELECTED, rows.mean(axis=0).astype(float).tolist(), strict=True)),
                        "median": dict(zip(SELECTED, np.median(rows, axis=0).astype(float).tolist(), strict=True)),
                        "proportion_positive": dict(zip(SELECTED, (rows > 0).mean(axis=0).astype(float).tolist(), strict=True))}
    return result


def _format_counts(urls: pd.Series) -> dict:
    values = urls.dropna().astype(str)
    scheme = values.str.match(r"^https?://", case=False)
    return {"rows": int(len(values)),
            "http": int(values.str.match(r"^http://", case=False).sum()),
            "https": int(values.str.match(r"^https://", case=False).sum()),
            "missing_or_other_scheme": int((~scheme).sum()),
            "outer_whitespace": int((values != values.str.strip()).sum()),
            "uppercase_scheme": int(values.str.match(r"^HTTPS?://").sum())}


def _train_test_vectors(root: Path, raw: pd.DataFrame) -> dict:
    urls = raw.URL.to_numpy()
    labels = (1 - raw.label.to_numpy(dtype=np.int8))
    maps = {}
    for split in ("train", "test"):
        with np.load(root / f"data/processed/urls/{split}.npz", allow_pickle=False) as archive:
            x, y, ids = archive["X"], archive["y"], archive["row_index"]
        current = {}
        for vector, label, row_id in zip(x, y, ids, strict=True):
            key = sha256(np.ascontiguousarray(vector).tobytes()).digest()
            current.setdefault(key, []).append((int(row_id), int(label), str(urls[row_id])))
        maps[split] = current
    shared = set(maps["train"]) & set(maps["test"])
    same_url_vectors = mixed_label_vectors = train_rows = test_rows = exact_url_pairs = 0
    for key in shared:
        left, right = maps["train"][key], maps["test"][key]
        train_rows += len(left); test_rows += len(right)
        common = {row[2] for row in left} & {row[2] for row in right}
        if common:
            same_url_vectors += 1
            exact_url_pairs += len(common)
        if len({row[1] for row in left + right}) > 1:
            mixed_label_vectors += 1
    return {"shared_unique_vectors": len(shared, ), "train_rows_affected": train_rows,
            "test_rows_affected": test_rows, "vectors_with_exact_url_overlap": same_url_vectors,
            "exact_url_pairs": exact_url_pairs,
            "vectors_with_different_urls_only": len(shared) - same_url_vectors,
            "vectors_with_mixed_labels": mixed_label_vectors}


def run(root: Path) -> dict:
    root = Path(root)
    processed, model_dir, reports = root / "data/processed/urls", root / "models/url", root / "reports/url"
    frozen = verify_frozen(processed, model_dir, reports)
    phi = pd.read_csv(root / "data/raw/urls/PhiUSIIL_Phishing_URL_Dataset.csv", usecols=["URL", "label"])
    external = pd.read_csv(root / "data/raw/urls/legitphish_v2_url_features_extracted1.csv", low_memory=False)
    external_url_column = "URL"
    label_column = "ClassLabel"
    if not {external_url_column, label_column}.issubset(external.columns):
        raise ValueError("Colonnes externes URL/ClassLabel absentes")
    with np.load(processed / "phiusiil_static_features.npz", allow_pickle=False) as archive:
        phi_features = archive["features"]
        phi_names = tuple(archive["feature_names"].tolist())
        if phi_names != FEATURE_NAMES:
            raise ValueError("Ordre des caractéristiques PhiUSIIL différent du modèle")
    phi_y = (1 - phi.label.to_numpy(dtype=np.int8)).astype(np.int8)

    valid_mask = []
    for url in external.URL:
        try:
            validate_url(url)
            valid_mask.append(True)
        except (TypeError, ValueError):
            valid_mask.append(False)
    valid_label = external[label_column].isin([0, 1]).to_numpy()
    eligible_mask = np.asarray(valid_mask, dtype=bool) & valid_label
    valid_external = external.iloc[np.flatnonzero(eligible_mask)].copy()
    ext_features = extract_features_batch(valid_external.URL.tolist())
    if ext_features.shape[1] != len(FEATURE_NAMES) or not np.isfinite(ext_features).all():
        raise ValueError("Matrice de caractéristiques externe invalide")
    ext_y = (1 - valid_external[label_column].to_numpy(dtype=np.int8)).astype(np.int8)
    provided_map = {"url_length": "url_length", "https_flag": "is_https",
                    "has_ip_address": "has_ip", "dot_count": "dot_count",
                    "url_entropy": "url_entropy", "subdomain_count": "subdomain_count",
                    "query_param_count": "query_param_count", "path_length": "path_length"}
    provided_consistency = {}
    for provided, extracted in provided_map.items():
        if provided not in valid_external:
            continue
        supplied = pd.to_numeric(valid_external[provided], errors="coerce").to_numpy(dtype=float)
        computed = ext_features[:, FEATURE_NAMES.index(extracted)].astype(float)
        present = np.isfinite(supplied)
        equal = np.isclose(supplied[present], computed[present], atol=1e-6, rtol=1e-6)
        provided_consistency[provided] = {"rows_compared": int(present.sum()),
                                          "exact_with_tolerance_rows": int(equal.sum()),
                                          "match_fraction": float(equal.mean()) if len(equal) else None,
                                          "max_absolute_difference": float(np.max(np.abs(supplied[present] - computed[present]))) if present.any() else None}
    cleaned, exclusions = prepare_external(external, phi)
    first_index = {url: i for i, url in enumerate(valid_external.URL)}
    survivor_indexes = np.asarray([first_index[url] for url in cleaned.URL], dtype=np.int64)
    survivor_features = ext_features[survivor_indexes]
    survivor_y = cleaned.label.to_numpy(dtype=np.int8)

    scaler = joblib.load(model_dir / "url_standard_scaler.joblib")
    if tuple(json.loads((model_dir / "feature_metadata.json").read_text())["feature_names"]) != FEATURE_NAMES:
        raise ValueError("Ordre du scaler différent de l'extracteur")
    ext_scaled = scaler.transform(survivor_features).astype(np.float32)
    results = {}
    for name, threshold in (("ann_baseline", .5), ("ann_improved", frozen["threshold"])):
        model = tf.keras.models.load_model(model_dir / f"{name}.keras", compile=False)
        scores = model(ext_scaled, training=False).numpy().ravel()
        pred = (scores >= threshold).astype(np.int8)
        results[name] = {"threshold": threshold,
                         "balanced_accuracy": float(balanced_accuracy_score(survivor_y, pred)),
                         "macro_f1": float(f1_score(survivor_y, pred, average="macro", zero_division=0)),
                         "per_class": {"legitimate": {"precision": float(precision_score(survivor_y, pred, pos_label=0, zero_division=0)),
                                                        "recall": float(recall_score(survivor_y, pred, pos_label=0, zero_division=0)),
                                                        "f1": float(f1_score(survivor_y, pred, pos_label=0, zero_division=0))},
                                       "phishing": {"precision": float(precision_score(survivor_y, pred, pos_label=1, zero_division=0)),
                                                      "recall": float(recall_score(survivor_y, pred, pos_label=1, zero_division=0)),
                                                      "f1": float(f1_score(survivor_y, pred, pos_label=1, zero_division=0))}},
                         "score_quantiles_retained_legitimate": np.quantile(scores[survivor_y == 0], [0, .1, .25, .5, .75, .9, 1]).astype(float).tolist()}

    counts = {"external_rows": len(external),
              "external_label_counts_source": {"phishing_0": int((external[label_column] == 0).sum()),
                                                "legitimate_1": int((external[label_column] == 1).sum()),
                                                "missing": int(external[label_column].isna().sum())},
              "valid_url_rows": int(sum(valid_mask)), "invalid_url_rows": int(len(external) - sum(valid_mask)),
              "retained_rows": len(cleaned), "retained_label_counts": {"legitimate": int((survivor_y == 0).sum()),
                                                                         "phishing": int((survivor_y == 1).sum())},
              "retained_legitimate_fraction_of_valid_legitimate": float((survivor_y == 0).sum() / (ext_y == 0).sum())}
    result = {"frozen": frozen,
              "label_conventions": {"phiusiil_source": {"0": "phishing", "1": "legitimate"},
                                    "external_source": {"0": "phishing", "1": "legitimate"},
                                    "model": {"0": "legitimate", "1": "phishing"}},
              "external_selected_columns": [external_url_column, label_column],
              "external_precomputed_feature_crosscheck": provided_consistency,
              "url_formats": {"phiusiil": _format_counts(phi.URL), "legitphish": _format_counts(external.URL)},
              "exclusions": exclusions, "counts": counts,
              "feature_distributions": {"phiusiil": _distribution(phi_features, phi_y),
                                         "legitphish_valid": _distribution(ext_features, ext_y),
                                         "legitphish_retained": _distribution(survivor_features, survivor_y)},
              "external_metrics": results,
              "train_test_vector_overlap": _train_test_vectors(root, phi),
              "features_order": list(FEATURE_NAMES)}
    (reports / "08bis_bias_diagnostics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return result


if __name__ == "__main__":
    summary = run(Path(__file__).resolve().parents[2])
    print(json.dumps({"counts": summary["counts"], "vector_overlap": summary["train_test_vector_overlap"],
                      "metrics": summary["external_metrics"]}, indent=2))
