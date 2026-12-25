"""Phase 12 : évaluation unique du holdout URL-Phish v2 déjà réservé.

Les URL sont traitées localement comme du texte. Ce module ne lit aucun label à
l'import; ``run`` vérifie les artefacts gelés avant de charger la colonne label.
Les règles de nettoyage proviennent du protocole des phases 09–10.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_curve

from phishguard.url_model.ann_baseline import configure_cpu
from phishguard.url_model.feature_extraction import FEATURE_NAMES, PSL_PATH, extract_features
from phishguard.url_model.generalization_prepare import (
    EXPECTED_HOLDOUT_SHA256, EXPECTED_LEGIT_SHA256, EXPECTED_PHI_SHA256,
    HOLDOUT_PATH, LEGIT_PATH, MODELS, PHI_PATH, PROCESSED, REPORTS, url_keys,
)
from phishguard.url_model.generalization_train import _metrics
from phishguard.url_model.generalization_uncertainty import group_bootstrap
from phishguard.url_model.preprocessing import file_sha256


RESULT_PATH = REPORTS / "12_external_results.json"
FIGURE_DIR = REPORTS / "figures"
THRESHOLD = 0.53
BOOTSTRAP_REPLICATES = 500
BOOTSTRAP_SEED = 42
EXPECTED_ROWS = 116_600
EXPECTED_PARAMETERS = 14_337


def _check_hash(path: Path, expected: str, name: str) -> str:
    actual = file_sha256(path)
    if actual != expected:
        raise ValueError(f"Empreinte incompatible : {name}")
    return actual


def verify_frozen_artifacts() -> dict:
    """Contrôles sans lecture des labels du holdout ni inférence."""
    preparation_path = REPORTS / "10_preparation.json"
    selection_path = REPORTS / "11_selection.json"
    preparation = json.loads(preparation_path.read_text(encoding="utf-8"))
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    metadata = json.loads((MODELS / "selection.json").read_text(encoding="utf-8"))
    internal = json.loads((REPORTS / "11_internal_test.json").read_text(encoding="utf-8"))
    training = json.loads((REPORTS / "11_training_results.json").read_text(encoding="utf-8"))

    if (selection.get("selected_architecture"), selection.get("selected_seed"),
            selection.get("model_file"), selection.get("threshold")) != (
            "ann2", 42, "ann2_seed42.keras", THRESHOLD):
        raise ValueError("Modèle, seed ou seuil différents du gel de phase 11")
    if selection.get("external_test_evaluated") is not False:
        raise ValueError("Sélection déjà marquée comme évaluée sur le holdout")
    if (training.get("holdout_labels_read") is not False or
            training.get("external_test_evaluated") is not False or
            preparation.get("holdout", {}).get("label_values_read") is not False):
        raise ValueError("État historique du holdout incohérent")
    selection_sha = _check_hash(selection_path, metadata["selection_file_sha256"], "sélection")
    if internal.get("selection_sha256") != selection_sha:
        raise ValueError("Test interne et sélection non alignés")
    for key in ("selected_architecture", "selected_seed", "model_file", "model_sha256",
                "threshold", "holdout_sha256", "scaler_sha256", "test_sha256"):
        if selection.get(key) != metadata.get(key):
            raise ValueError(f"Métadonnées de sélection incompatibles : {key}")
    if selection.get("holdout_sha256") != EXPECTED_HOLDOUT_SHA256:
        raise ValueError("Holdout différent de la version acceptée")
    if (preparation.get("feature_count") != 30 or
            tuple(preparation.get("feature_names", ())) != FEATURE_NAMES or
            preparation.get("label_convention") != {"0": "legitimate", "1": "phishing"}):
        raise ValueError("Ordre des features ou convention de labels modifié")
    if preparation.get("holdout", {}).get("phase12_rule") != (
            "exclude every conflicting canonical URL; retain first occurrence of same-label duplicates"):
        raise ValueError("Règle de déduplication différente du protocole")
    _check_hash(preparation_path, selection["preparation_sha256"], "préparation")
    for name, path, expected in (
        ("holdout", HOLDOUT_PATH, EXPECTED_HOLDOUT_SHA256),
        ("PhiUSIIL", PHI_PATH, EXPECTED_PHI_SHA256),
        ("LegitPhish", LEGIT_PATH, EXPECTED_LEGIT_SHA256),
        ("PSL", PSL_PATH, preparation["source_fingerprints"]["psl"]),
        ("modèle", MODELS / selection["model_file"], selection["model_sha256"]),
        ("scaler", MODELS / "scaler.joblib", selection["scaler_sha256"]),
        ("manifest", PROCESSED / "manifest.csv.gz",
         preparation["artifact_fingerprints"]["manifest"]),
    ):
        _check_hash(path, expected, name)
    for split in ("train", "val", "test"):
        expected = selection[f"{split}_sha256"]
        if expected != preparation["artifact_fingerprints"][split]:
            raise ValueError(f"Empreinte {split} non alignée")
        _check_hash(PROCESSED / f"{split}.npz", expected, split)
    if internal.get("test_sha256") != selection["test_sha256"]:
        raise ValueError("Test interne modifié après sélection")
    if HOLDOUT_PATH.stat().st_size == 0:
        raise ValueError("Holdout vide")
    scaler = joblib.load(MODELS / "scaler.joblib")
    if (getattr(scaler, "n_features_in_", None) != len(FEATURE_NAMES) or
            int(scaler.n_samples_seen_) != preparation["scaler_fit_rows"] or
            not np.allclose(scaler.mean_, preparation["scaler_mean"]) or
            not np.allclose(scaler.scale_, preparation["scaler_scale"])):
        raise ValueError("Scaler non conforme au Train v2")
    return {"preparation": preparation, "selection": selection,
            "selection_sha256": selection_sha, "scaler": scaler}


def clean_holdout(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Nettoyage prédéfini, dans l'ordre CSV; aucune règle liée aux scores."""
    if list(frame.columns) != ["url", "label"]:
        raise ValueError("Colonnes attendues : url, label")
    work = frame.loc[:, ["url", "label"]].copy().reset_index(drop=True)
    total = len(work)
    # URL-Phish v2 : 0 légitime, 1 phishing. Aucun renversement des labels.
    valid_label = work["label"].astype("string").isin(["0", "1"])
    invalid_label_rows = int((~valid_label).sum())
    work = work.loc[valid_label].copy()
    work["label"] = work["label"].astype(np.int8)
    keys = [url_keys(url) for url in work["url"]]
    work["canonical_url"] = [key for key, _ in keys]
    work["group"] = [group for _, group in keys]
    invalid_url = work["canonical_url"].isna() | work["group"].isna()
    invalid_url_rows = int(invalid_url.sum())
    work = work.loc[~invalid_url].copy()
    conflict = work.groupby("canonical_url", sort=False)["label"].transform("nunique").gt(1)
    conflicting_keys = int(work.loc[conflict, "canonical_url"].nunique())
    conflicting_rows = int(conflict.sum())
    work = work.loc[~conflict].copy()
    same_label_duplicates = work.duplicated("canonical_url", keep="first")
    duplicate_rows = int(same_label_duplicates.sum())
    work = work.loc[~same_label_duplicates].reset_index(drop=True)
    if len(work) != total - invalid_label_rows - invalid_url_rows - conflicting_rows - duplicate_rows:
        raise AssertionError("Comptage de nettoyage incohérent")
    if work.empty or set(work["label"].unique()) != {0, 1}:
        raise ValueError("Le holdout nettoyé doit contenir les deux classes")
    return work, {"raw_rows": total, "invalid_or_missing_label_rows": invalid_label_rows,
                  "invalid_url_rows": invalid_url_rows,
                  "conflicting_canonical_keys": conflicting_keys,
                  "conflicting_rows_excluded": conflicting_rows,
                  "same_label_duplicate_rows_removed": duplicate_rows,
                  "evaluated_rows": len(work),
                  "legitimate": int((work["label"] == 0).sum()),
                  "phishing": int((work["label"] == 1).sum()),
                  "domain_groups": int(work["group"].nunique())}


def verify_separation(cleaned: pd.DataFrame, manifest_path: Path) -> dict:
    """Aucune URL canonique ni groupe eTLD+1 commun au développement."""
    development = pd.read_csv(manifest_path, usecols=["canonical_url", "group"],
                              dtype="string")
    shared_urls = set(cleaned["canonical_url"]) & set(development["canonical_url"])
    shared_groups = set(cleaned["group"]) & set(development["group"])
    if shared_urls or shared_groups:
        raise ValueError("Chevauchement holdout / développement détecté")
    return {"shared_canonical_urls": 0, "shared_domain_groups": 0,
            "development_rows": len(development)}


def evaluate_scores(y: np.ndarray, score: np.ndarray, threshold: float = THRESHOLD) -> dict:
    """Métriques de phase 11, complétées par les mesures pour la classe légitime."""
    y = np.asarray(y)
    score = np.asarray(score)
    if (y.ndim != 1 or score.ndim != 1 or len(y) != len(score) or
            set(np.unique(y)) != {0, 1} or not np.isfinite(score).all() or
            np.any((score < 0) | (score > 1))):
        raise ValueError("Labels ou scores invalides")
    result = _metrics(y, score, threshold)
    tn, fp, fn, tp = (result[key] for key in ("tn", "fp", "fn", "tp"))
    result["accuracy"] = float((tn + tp) / len(y))
    result["f1_phishing"] = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
    result["precision_legitimate"] = float(tn / (tn + fn)) if (tn + fn) else 0.0
    result["recall_legitimate"] = result["specificity"]
    result["f1_legitimate"] = float(2 * tn / (2 * tn + fp + fn)) if (2 * tn + fp + fn) else 0.0
    result["confusion_matrix"] = [[tn, fp], [fn, tp]]
    return result


def save_figures(y: np.ndarray, score: np.ndarray, metrics: dict,
                 figure_dir: Path = FIGURE_DIR) -> dict[str, str]:
    """Figures agrégées seulement; aucune URL brute ou cliquable."""
    figure_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    paths = {}

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(np.asarray(metrics["confusion_matrix"]),
                           display_labels=["Légitime", "Phishing"]).plot(
                               ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title("URL-Phish v2 — matrice de confusion")
    fig.tight_layout()
    path = figure_dir / "12_external_confusion.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    paths["confusion"] = str(path)

    fpr, tpr, _ = roc_curve(y, score)
    precision, recall, _ = precision_recall_curve(y, score)
    for name, x, z, xlabel, ylabel, title in (
        ("roc", fpr, tpr, "Taux de faux positifs", "Recall phishing", "Courbe ROC"),
        ("precision_recall", recall, precision, "Recall phishing", "Precision phishing",
         "Courbe precision–recall"),
    ):
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(x, z, linewidth=2)
        ax.set(xlabel=xlabel, ylabel=ylabel, title=f"URL-Phish v2 — {title}", xlim=(0, 1), ylim=(0, 1))
        fig.tight_layout()
        path = figure_dir / f"12_external_{name}.png"
        fig.savefig(path, dpi=170)
        plt.close(fig)
        paths[name] = str(path)

    fig, ax = plt.subplots(figsize=(7, 5))
    bins = np.linspace(0, 1, 51)
    for label, name in ((0, "Légitime"), (1, "Phishing")):
        ax.hist(score[y == label], bins=bins, alpha=0.55, density=True, label=name)
    ax.axvline(THRESHOLD, linestyle="--", color="black", label="Seuil gelé 0,53")
    ax.set(xlabel="Score sigmoid", ylabel="Densité", title="URL-Phish v2 — scores par classe")
    ax.legend()
    fig.tight_layout()
    path = figure_dir / "12_external_scores.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    paths["scores"] = str(path)
    return paths


def run() -> dict:
    """Exécuter manuellement une seule fois après autorisation de phase 12."""
    if RESULT_PATH.exists():
        raise FileExistsError("Résultat phase 12 déjà présent; évaluation répétée refusée")
    frozen = verify_frozen_artifacts()
    cpu = configure_cpu()
    started = perf_counter()

    # Première lecture des labels du holdout : uniquement après tous les contrôles gelés.
    raw = pd.read_csv(HOLDOUT_PATH, usecols=["url", "label"],
                      dtype={"url": "string", "label": "string"})[["url", "label"]]
    if len(raw) != EXPECTED_ROWS:
        raise ValueError("Effectif brut du holdout différent de la phase 10")
    cleaned, cleaning = clean_holdout(raw)
    del raw
    overlap = verify_separation(cleaned, PROCESSED / "manifest.csv.gz")

    matrix = np.empty((len(cleaned), len(FEATURE_NAMES)), dtype=np.float32)
    for index, url in enumerate(cleaned["url"]):
        features = extract_features(url)
        if tuple(features) != FEATURE_NAMES:
            raise ValueError("Ordre des features modifié")
        matrix[index] = tuple(features.values())
    if not np.isfinite(matrix).all():
        raise ValueError("Features externes non finies")
    x = frozen["scaler"].transform(matrix).astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Features externes standardisées non finies")
    model = tf.keras.models.load_model(MODELS / frozen["selection"]["model_file"], compile=False)
    if model.count_params() != EXPECTED_PARAMETERS or model.input_shape[-1] != len(FEATURE_NAMES):
        raise ValueError("Architecture ANN 2 v2 inattendue")
    score = model.predict(x, batch_size=256, verbose=0).reshape(-1)
    y = cleaned["label"].to_numpy(dtype=np.int8)
    metrics = evaluate_scores(y, score)
    bootstrap = group_bootstrap(y, score, cleaned["group"].to_numpy(dtype=str),
                                THRESHOLD, replicates=BOOTSTRAP_REPLICATES,
                                seed=BOOTSTRAP_SEED)
    figures = save_figures(y, score, metrics)
    result = {
        "experiment": "url_generalization_v2_external_phase12",
        "dataset": "URL-Phish v2, DOI 10.17632/65z9twcx3r.2",
        "label_convention": {"0": "legitimate", "1": "phishing"},
        "holdout_sha256": EXPECTED_HOLDOUT_SHA256,
        "selection_sha256": frozen["selection_sha256"],
        "model_file": frozen["selection"]["model_file"],
        "model_sha256": frozen["selection"]["model_sha256"],
        "scaler_sha256": frozen["selection"]["scaler_sha256"],
        "threshold": THRESHOLD,
        "score_interpretation": "sigmoid score, not calibrated probability",
        "cpu": cpu,
        "cleaning": cleaning, "separation": overlap,
        "metrics": metrics, "group_bootstrap": bootstrap,
        "figures": figures, "seconds": perf_counter() - started,
        "provenance_limit": "PhishTank collection partly shared with LegitPhish",
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    # Création exclusive : aucune seconde évaluation ne remplace le résultat initial.
    with RESULT_PATH.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return result


if __name__ == "__main__":
    output = run()
    print(json.dumps({"cleaning": output["cleaning"], "metrics": output["metrics"],
                      "group_bootstrap": output["group_bootstrap"],
                      "seconds": output["seconds"]}, indent=2, ensure_ascii=False))
