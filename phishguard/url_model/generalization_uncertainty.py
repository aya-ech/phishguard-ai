"""Intervalles bootstrap par domaine pour la sélection URL v2 déjà figée."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import tensorflow as tf

from phishguard.url_model.generalization_prepare import MODELS, PROCESSED, REPORTS, file_sha256


REPLICATES = 500
BOOTSTRAP_SEED = 42


def group_bootstrap(y: np.ndarray, score: np.ndarray, groups: np.ndarray,
                    threshold: float, replicates: int = REPLICATES,
                    seed: int = BOOTSTRAP_SEED) -> dict:
    """Percentiles 2,5/97,5 après tirage de domaines avec remise."""
    if not (len(y) == len(score) == len(groups)):
        raise ValueError("Longueurs bootstrap incohérentes")
    unique, inverse = np.unique(groups, return_inverse=True)
    predicted = score >= threshold
    counts = np.column_stack([
        np.bincount(inverse, weights=(y == 0) & ~predicted, minlength=len(unique)),
        np.bincount(inverse, weights=(y == 0) & predicted, minlength=len(unique)),
        np.bincount(inverse, weights=(y == 1) & ~predicted, minlength=len(unique)),
        np.bincount(inverse, weights=(y == 1) & predicted, minlength=len(unique)),
    ])
    rng = np.random.default_rng(seed)
    metrics = {"macro_f1": [], "balanced_accuracy": []}
    for _ in range(replicates):
        sampled = counts[rng.integers(0, len(unique), size=len(unique))].sum(axis=0)
        tn, fp, fn, tp = sampled
        f1_legit = 2 * tn / (2 * tn + fp + fn) if 2 * tn + fp + fn else 0.0
        f1_phish = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        specificity = tn / (tn + fp) if tn + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        metrics["macro_f1"].append((f1_legit + f1_phish) / 2)
        metrics["balanced_accuracy"].append((specificity + recall) / 2)
    return {"rows": len(y), "groups": len(unique), "replicates": replicates,
            "seed": seed, "intervals": {
                key: {"lower_95": float(np.quantile(values, .025)),
                      "upper_95": float(np.quantile(values, .975))}
                for key, values in metrics.items()}}


def run() -> dict:
    selection_path = REPORTS / "11_selection.json"
    selection = json.loads(selection_path.read_text())
    internal_test = json.loads((REPORTS / "11_internal_test.json").read_text())
    if internal_test["selection_sha256"] != file_sha256(selection_path):
        raise ValueError("Sélection modifiée après le Test interne")
    model_path = MODELS / selection["model_file"]
    if file_sha256(model_path) != selection["model_sha256"]:
        raise ValueError("Checkpoint sélectionné modifié")
    manifest = pd.read_csv(PROCESSED / "manifest.csv.gz", usecols=["group", "split"])
    scores_path = REPORTS / "validation_scores.npz"
    with np.load(scores_path, allow_pickle=False) as archive:
        val_score = archive[f"{selection['selected_architecture']}_seed{selection['selected_seed']}"]
    with np.load(PROCESSED / "val.npz", allow_pickle=False) as archive:
        y_val, idx_val = archive["y"], archive["row_index"]
    with np.load(PROCESSED / "test.npz", allow_pickle=False) as archive:
        x_test, y_test, idx_test = archive["X"], archive["y"], archive["row_index"]
    if file_sha256(PROCESSED / "test.npz") != selection["test_sha256"]:
        raise ValueError("Test interne modifié")
    model = tf.keras.models.load_model(model_path, compile=False)
    test_score = model(x_test, training=False).numpy().reshape(-1)
    result = {
        "experiment": "url_generalization_v2", "selection_sha256": file_sha256(selection_path),
        "threshold": selection["threshold"], "selected_model": selection["model_file"],
        "validation": group_bootstrap(y_val, val_score,
                                       manifest.iloc[idx_val]["group"].to_numpy(),
                                       selection["threshold"]),
        "internal_test": group_bootstrap(y_test, test_score,
                                         manifest.iloc[idx_test]["group"].to_numpy(),
                                         selection["threshold"]),
        "holdout_labels_read": False,
    }
    (REPORTS / "11_group_bootstrap.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
