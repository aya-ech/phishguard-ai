"""Évaluation externe sur CSV local, avec exclusion stricte des chevauchements.

La source externe doit fournir des URL brutes et des labels 0=phishing,
1=légitime. Les URL sont uniquement parsées, jamais résolues ou visitées.
"""

from __future__ import annotations

from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from phishguard.url_model.ann_baseline import validation_metrics
from phishguard.url_model.error_analysis import verify_frozen
from phishguard.url_model.feature_extraction import extract_features_batch, validate_url
from phishguard.url_model.preprocessing import file_sha256, registrable_domain_group


def _columns(frame: pd.DataFrame) -> tuple[str, str]:
    normalized = {str(col).strip().lower(): str(col) for col in frame.columns}
    label = normalized.get("label", normalized.get("classlabel"))
    if "url" not in normalized or label is None:
        raise ValueError("CSV externe : colonnes URL et label/ClassLabel requises")
    return normalized["url"], label


def prepare_external(external: pd.DataFrame, phiusiil: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Écarte manquants, invalides, conflits, doublons et tout chevauchement."""
    url_col, label_col = _columns(external)
    p_url_col, _ = _columns(phiusiil)
    data = external[[url_col, label_col]].rename(columns={url_col: "URL", label_col: "label"}).copy()
    counts = {"original_rows": len(data)}
    data["label"] = pd.to_numeric(data["label"], errors="coerce")
    counts["original_label_counts"] = {"phishing_0": int((data["label"] == 0).sum()),
                                       "legitimate_1": int((data["label"] == 1).sum())}
    by_label = {}
    def record(name: str, mask: pd.Series) -> None:
        by_label[name] = {"phishing_0": int(((data["label"] == 0) & mask).sum()),
                          "legitimate_1": int(((data["label"] == 1) & mask).sum())}
    missing = data["URL"].isna() | data["label"].isna()
    counts["missing_rows_excluded"] = int(missing.sum())
    record("missing", missing)
    data = data.loc[~missing].copy()
    invalid_labels = ~data["label"].isin([0, 1])
    counts["invalid_label_rows_excluded"] = int(invalid_labels.sum())
    record("invalid_label", invalid_labels)
    data = data.loc[~invalid_labels].copy()
    valid = []
    for url in data["URL"]:
        try:
            validate_url(url)
            valid.append(True)
        except (TypeError, ValueError):
            valid.append(False)
    counts["invalid_url_rows_excluded"] = len(valid) - sum(valid)
    record("invalid_url", pd.Series(~np.asarray(valid), index=data.index))
    data = data.iloc[np.flatnonzero(valid)].copy()
    conflict = data.groupby("URL", sort=False)["label"].transform("nunique").gt(1)
    counts["conflicting_urls_excluded"] = int(data.loc[conflict, "URL"].nunique())
    counts["conflicting_rows_excluded"] = int(conflict.sum())
    record("conflict", conflict)
    data = data.loc[~conflict].copy()
    duplicated = data.duplicated(subset=["URL", "label"])
    counts["duplicate_rows_excluded"] = int(duplicated.sum())
    record("duplicate", duplicated)
    data = data.loc[~duplicated].copy()
    internal_urls = set(phiusiil[p_url_col].dropna().astype(str))
    same_url = data["URL"].isin(internal_urls)
    counts["phiusiil_exact_url_overlap_excluded"] = int(same_url.sum())
    record("exact_url_overlap", same_url)
    data = data.loc[~same_url].copy()
    internal_domains = {registrable_domain_group(url) for url in internal_urls}
    groups = data["URL"].map(registrable_domain_group)
    same_domain = groups.isin(internal_domains)
    counts["phiusiil_domain_overlap_excluded"] = int(same_domain.sum())
    record("domain_overlap", same_domain)
    data = data.loc[~same_domain].copy().reset_index(drop=True)
    data["label"] = (1 - data["label"].astype(np.int8)).astype(np.int8)
    counts["remaining_rows"] = len(data)
    counts["remaining_legitimate"] = int((data["label"] == 0).sum())
    counts["remaining_phishing"] = int((data["label"] == 1).sum())
    counts["remaining_registrable_domains"] = int(groups.loc[~same_domain].nunique())
    counts["excluded_by_original_label"] = by_label
    return data, counts


def evaluate_external(root: Path, csv_path: Path) -> dict:
    """Applique extracteur/scaler/modèles figés ; n'enregistre aucune URL brute."""
    root, csv_path = Path(root), Path(csv_path)
    processed, models, reports = root / "data/processed/urls", root / "models/url", root / "reports/url"
    frozen = verify_frozen(processed, models, reports)
    external = pd.read_csv(csv_path, low_memory=False)
    phiusiil = pd.read_csv(root / "data/raw/urls/PhiUSIIL_Phishing_URL_Dataset.csv", usecols=["URL", "label"])
    cleaned, exclusions = prepare_external(external, phiusiil)
    if not len(cleaned) or cleaned["label"].nunique() < 2:
        raise ValueError("Dataset externe insuffisant après exclusions pour les métriques demandées")
    features = extract_features_batch(cleaned["URL"].tolist())
    scaler = joblib.load(models / "url_standard_scaler.joblib")
    x = scaler.transform(features).astype(np.float32)
    y = cleaned["label"].to_numpy(dtype=np.int8)
    results = {}
    for name, threshold in (("ann_baseline", .5), ("ann_improved", frozen["threshold"])):
        model = tf.keras.models.load_model(models / f"{name}.keras", compile=False)
        scores = model(x, training=False).numpy().ravel()
        results[name] = validation_metrics(y, scores, threshold)
    previous = json.loads((reports / "06_test_results.json").read_text())
    internal = {"ann_baseline": previous["models"]["ann_baseline"]["metrics_at_05"],
                "ann_improved": previous["selected_at_optimized_threshold"]}
    save_comparison_figure(internal, results, reports / "figures" / "26_external_comparison.png")
    return {"source_file_sha256": file_sha256(csv_path), "exclusions": exclusions,
            "label_convention_source": {"0": "phishing", "1": "legitimate"},
            "label_convention_evaluation": {"0": "legitimate", "1": "phishing"},
            "models": results, "frozen": frozen}


def save_comparison_figure(internal: dict, external: dict, path: Path) -> None:
    """Compare les métriques aux seuils figés, en rappelant les cohortes distinctes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    names = ("ann_baseline", "ann_improved")
    metrics = ("precision", "recall", "f1", "roc_auc", "pr_auc_trapezoid")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, name, title in zip(axes, names, ("ANN 1 · seuil 0,5", "ANN 2 · seuil 0,52"), strict=True):
        positions = np.arange(len(metrics))
        ax.bar(positions - .18, [internal[name][key] for key in metrics], width=.36,
               label="PhiUSIIL Test", color="#2563eb")
        ax.bar(positions + .18, [external[name][key] for key in metrics], width=.36,
               label="LegitPhish filtré", color="#dc2626")
        ax.set(xticks=positions, xticklabels=["Prec.", "Recall", "F1", "ROC-AUC", "PR-AUC"],
               title=title, ylim=(0, 1.05), ylabel="Score")
        ax.legend(loc="lower left", frameon=True)
    fig.suptitle("Généralisation externe — cohortes et prévalences distinctes")
    fig.tight_layout(); fig.savefig(path, dpi=170); plt.close(fig)
