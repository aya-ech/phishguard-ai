"""Comparaison des ANN URL : sélection sur Validation, puis Test figé.

Les fonctions imposent deux étapes : ``select_on_validation`` écrit le choix
et le seuil avant que ``evaluate_frozen_test`` ne charge les valeurs Test.
"""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import precision_recall_curve, roc_curve

from phishguard.url_model.ann_baseline import (
    EXPECTED_ROWS, configure_cpu, validation_metrics,
)
from phishguard.url_model.preprocessing import file_sha256

NAMES = ("ann_baseline", "ann_improved")
MODEL_FILES = {name: f"{name}.keras" for name in NAMES}
RESULT_FILES = {"ann_baseline": "04_ann_baseline_results.json",
                "ann_improved": "05_ann_improved_results.json"}
INPUT_FILES = {"manifest": "split_manifest.csv.gz", "train": "train.npz",
               "val": "val.npz", "test": "test.npz"}


def verify_fingerprints(processed_dir: Path, model_dir: Path, baseline: dict, improved: dict) -> dict:
    current = {key: file_sha256(processed_dir / filename) for key, filename in INPUT_FILES.items()}
    current["scaler"] = file_sha256(model_dir / "url_standard_scaler.joblib")
    current["feature_metadata"] = file_sha256(model_dir / "feature_metadata.json")
    if (current != baseline["input_fingerprints_after"]
            or current != improved["input_fingerprints_after"]):
        raise ValueError("Partitions ou scaler modifiés depuis les entraînements")
    for name, result in (("ann_baseline", baseline), ("ann_improved", improved)):
        if file_sha256(model_dir / MODEL_FILES[name]) != result["model_sha256"]:
            raise ValueError(f"Empreinte de {name} invalide")
    return current


def timed_scores(model: tf.keras.Model, x: np.ndarray, repeats: int = 3):
    """Temps médian de trois passages, après préchauffage, sans chargement disque."""
    warmup = model(x[:256], training=False).numpy()
    if not np.isfinite(warmup).all():
        raise ValueError("Préchauffage non fini")
    durations = []
    scores = None
    for _ in range(repeats):
        started = perf_counter()
        scores = model(x, training=False).numpy().reshape(-1)
        durations.append(perf_counter() - started)
    if scores is None or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Scores d'inférence invalides")
    return scores, {"median_seconds": float(np.median(durations)),
                    "repeats_seconds": durations,
                    "milliseconds_per_1000_urls": float(np.median(durations) * 1e6 / len(x))}


def choose_model(comparison: dict) -> str:
    """Priorité lexicographique prédéfinie : F1, recall, precision, coût."""
    def key(name):
        row = comparison[name]
        m = row["metrics"]
        return (m["f1"], m["recall"], m["precision"],
                -row["parameters"], -row["inference"]["median_seconds"])
    return max(NAMES, key=key)


def threshold_scan(y: np.ndarray, scores: np.ndarray) -> tuple[pd.DataFrame, dict]:
    """Grille Validation seulement ; égalité F1 puis recall puis seuil bas."""
    records = []
    y = np.asarray(y, dtype=np.int8)
    scores = np.asarray(scores)
    for integer in range(1, 100):
        threshold = integer / 100
        predicted = scores >= threshold
        tp = int(np.count_nonzero(predicted & (y == 1)))
        fp = int(np.count_nonzero(predicted & (y == 0)))
        fn = int(np.count_nonzero(~predicted & (y == 1)))
        tn = int(np.count_nonzero(~predicted & (y == 0)))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        records.append({"threshold": threshold, "precision": precision,
                        "recall": recall, "f1": f1,
                        "tn": tn, "fp": fp, "fn": fn, "tp": tp})
    frame = pd.DataFrame.from_records(records)
    best = max(records, key=lambda r: (r["f1"], r["recall"], -r["threshold"]))
    return frame, best


def _confusion_plot(axes, metrics: list[dict], titles: list[str]):
    for ax, m, title in zip(axes, metrics, titles, strict=True):
        counts = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        ax.imshow(counts, cmap="Blues")
        ax.grid(False)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{counts[i,j]:,}", ha="center", va="center", fontsize=12,
                        color="white" if counts[i,j] > counts.max() / 2 else "#0f172a")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Légitime", "Phishing"],
               yticklabels=["Légitime", "Phishing"], xlabel="Prédiction", ylabel="Vérité",
               title=title)


def save_validation_figures(y: np.ndarray, scores: dict, rows: dict,
                            scan: pd.DataFrame, figures_dir: Path):
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    labels = ["ANN 1", "ANN 2"]
    colors = ["#2563eb", "#dc2626"]
    metrics = ["accuracy", "precision", "recall", "f1", "specificity", "roc_auc", "pr_auc_trapezoid"]
    fig, ax = plt.subplots(figsize=(10, 5))
    pos = np.arange(len(metrics))
    for i, name in enumerate(NAMES):
        ax.plot(pos, [rows[name]["metrics"][m] for m in metrics], marker="o",
                markersize=6, linewidth=2, label=labels[i], color=colors[i])
    ax.set(xticks=pos, xticklabels=["Accuracy", "Precision", "Recall", "F1", "Specificity", "ROC-AUC", "PR-AUC"],
           ylabel="Score", ylim=(.99, 1.001), title="ANN 1 et ANN 2 — Validation, seuil 0,5")
    ax.tick_params(axis="x", rotation=25)
    ax.legend(); fig.tight_layout(); fig.savefig(figures_dir / "16_validation_metrics.png", dpi=170); plt.close(fig)
    for kind, filename in (("roc", "17_validation_roc_overlay.png"),
                           ("pr", "18_validation_pr_overlay.png")):
        fig, ax = plt.subplots(figsize=(7, 6))
        for i, name in enumerate(NAMES):
            if kind == "roc":
                xx, yy, _ = roc_curve(y, scores[name])
                auc_value = rows[name]["metrics"]["roc_auc"]
            else:
                yy, xx, _ = precision_recall_curve(y, scores[name])
                auc_value = rows[name]["metrics"]["pr_auc_trapezoid"]
            ax.plot(xx, yy, label=f"{labels[i]} · AUC {auc_value:.5f}", color=colors[i], linewidth=2)
        if kind == "roc":
            ax.plot([0,1],[0,1],"--",color="#64748b",label="Aléatoire")
            ax.set(xlabel="Taux de faux positifs",ylabel="Taux de vrais positifs",title="ROC — Validation")
        else:
            ax.axhline(y.mean(),ls="--",color="#64748b",label="Prévalence phishing")
            ax.set(xlabel="Recall",ylabel="Precision",title="Precision–Recall — Validation",ylim=(0,1.02))
        ax.legend(); fig.tight_layout(); fig.savefig(figures_dir / filename,dpi=170); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    _confusion_plot(axes, [rows[name]["metrics"] for name in NAMES], labels)
    fig.suptitle("Matrices de confusion — Validation, seuil 0,5", y=1.02)
    fig.tight_layout(); fig.savefig(figures_dir / "19_validation_confusion_comparison.png", dpi=170, bbox_inches="tight"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 5))
    for col, color in (("precision", "#2563eb"), ("recall", "#dc2626"), ("f1", "#059669")):
        ax.plot(scan.threshold, scan[col], label=col.capitalize(), color=color, linewidth=2)
    best = max(scan.to_dict("records"), key=lambda r: (r["f1"], r["recall"], -r["threshold"]))
    ax.axvline(best["threshold"], ls="--", color="#64748b", label="Meilleur F1 (grille)")
    ax.set(xlabel="Seuil sur Validation", ylabel="Score", title="Precision, Recall et F1 selon le seuil", xlim=(.01,.99), ylim=(.90,1.005))
    ax.legend(); fig.tight_layout(); fig.savefig(figures_dir / "20_validation_threshold_scan.png", dpi=170); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, key, ylabel, vals in ((axes[0], "fit_seconds", "Secondes", [rows[n]["training_seconds"] for n in NAMES]),
                                  (axes[1], "inference", "ms / 1 000 URL", [rows[n]["inference"]["milliseconds_per_1000_urls"] for n in NAMES]),
                                  (axes[2], "parameters", "Paramètres", [rows[n]["parameters"] for n in NAMES])):
        bars = ax.bar(labels, vals, color=colors)
        ax.bar_label(bars, fmt="%.2f" if key != "parameters" else "%d", padding=3)
        ax.set(ylabel=ylabel, title={"fit_seconds":"Entraînement", "inference":"Inférence", "parameters":"Complexité"}[key])
    fig.tight_layout(); fig.savefig(figures_dir / "21_model_costs.png", dpi=170); plt.close(fig)


def select_on_validation(processed_dir: Path, model_dir: Path, reports_dir: Path) -> dict:
    """Évalue Validation, sélectionne et écrit le seuil avant ouverture du Test."""
    processed_dir, model_dir, reports_dir = map(Path, (processed_dir, model_dir, reports_dir))
    cpu = configure_cpu()
    source = {name: json.loads((reports_dir / RESULT_FILES[name]).read_text()) for name in NAMES}
    hashes = verify_fingerprints(processed_dir, model_dir, source[NAMES[0]], source[NAMES[1]])
    with np.load(processed_dir / "val.npz", allow_pickle=False) as archive:
        x, y, row_index = (archive[key] for key in ("X", "y", "row_index"))
    if x.shape != (EXPECTED_ROWS["val"], 30) or set(np.unique(y)) != {0,1}:
        raise ValueError("Validation invalide")
    score_arrays, rows = {}, {}
    for name in NAMES:
        model = tf.keras.models.load_model(model_dir / MODEL_FILES[name], compile=False)
        scores, timing = timed_scores(model, x)
        metrics = validation_metrics(y, scores)
        if any(abs(metrics[key] - source[name]["validation_metrics"][key]) > 1e-6
               for key in ("accuracy", "precision", "recall", "f1", "specificity", "roc_auc",
                           "pr_auc_trapezoid", "average_precision")):
            raise ValueError(f"Métriques {name} non reproductibles")
        score_arrays[name] = scores
        rows[name] = {"metrics": metrics, "parameters": int(model.count_params()),
                      "training_seconds": source[name]["fit_seconds"],
                      "inference": timing, "model_bytes": (model_dir / MODEL_FILES[name]).stat().st_size,
                      "model_sha256": source[name]["model_sha256"]}
        del model
    selected = choose_model(rows)
    scan, best = threshold_scan(y, score_arrays[selected])
    scan_path = reports_dir / "06_threshold_scan_validation.csv"
    scan.to_csv(scan_path, index=False)
    save_validation_figures(y, score_arrays, rows, scan, reports_dir / "figures")
    selected_metrics = validation_metrics(y, score_arrays[selected], best["threshold"])
    selection = {"selected_model": selected, "model_file": MODEL_FILES[selected],
                 "model_sha256": rows[selected]["model_sha256"],
                 "threshold": best["threshold"],
                 "selection_order": ["validation_f1", "validation_recall", "validation_precision",
                                     "fewer_parameters", "faster_inference"],
                 "threshold_order": ["validation_f1", "validation_recall", "lower_threshold"],
                 "threshold_grid": {"start": .01, "stop": .99, "step": .01},
                 "validation_at_05": rows[selected]["metrics"],
                 "validation_at_selected_threshold": selected_metrics,
                 "input_fingerprints": hashes,
                 "scaler_sha256": hashes["scaler"],
                 "feature_metadata_sha256": hashes["feature_metadata"]}
    selection_path = reports_dir / "06_selection.json"
    selection_path.write_text(json.dumps(selection, indent=2) + "\n")
    (model_dir / "selected_model_metadata.json").write_text(json.dumps(selection, indent=2) + "\n")
    summary = {"validation_rows": len(y), "class_counts": {"legitimate": int((y==0).sum()),
                                                                "phishing": int((y==1).sum())},
               "models": rows, "selected_model": selected,
               "threshold_scan_best": best, "selected_validation_metrics": selected_metrics,
               "selection_sha256": file_sha256(selection_path),
               "threshold_scan_sha256": file_sha256(scan_path), "cpu": cpu}
    (reports_dir / "06_validation_comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def evaluate_frozen_test(processed_dir: Path, model_dir: Path, reports_dir: Path) -> dict:
    """N'ouvre Test qu'après sélection enregistrée ; ne modifie jamais le choix."""
    processed_dir, model_dir, reports_dir = map(Path, (processed_dir, model_dir, reports_dir))
    selection_path = reports_dir / "06_selection.json"
    validation_path = reports_dir / "06_validation_comparison.json"
    if not selection_path.exists() or not validation_path.exists():
        raise FileNotFoundError("Sélection Validation absente : Test reste fermé")
    selection_sha = file_sha256(selection_path)
    selection = json.loads(selection_path.read_text())
    validation = json.loads(validation_path.read_text())
    if (selection_sha != validation["selection_sha256"]
            or selection["selected_model"] != validation["selected_model"]
            or selection["threshold"] != validation["threshold_scan_best"]["threshold"]
            or file_sha256(model_dir / selection["model_file"]) != selection["model_sha256"]
            or file_sha256(model_dir / "selected_model_metadata.json") != selection_sha):
        raise ValueError("Sélection non figée ou modifiée")
    source = {name: json.loads((reports_dir / RESULT_FILES[name]).read_text()) for name in NAMES}
    hashes = verify_fingerprints(processed_dir, model_dir, source[NAMES[0]], source[NAMES[1]])
    if hashes != selection["input_fingerprints"]:
        raise ValueError("Entrées modifiées après sélection")
    # Première lecture des valeurs Test, après tous les contrôles ci-dessus.
    with np.load(processed_dir / "test.npz", allow_pickle=False) as archive:
        x, y, row_index = (archive[key] for key in ("X", "y", "row_index"))
    if x.shape != (EXPECTED_ROWS["test"], 30) or set(np.unique(y)) != {0,1} or not np.isfinite(x).all():
        raise ValueError("Test invalide")
    with np.load(processed_dir / "val.npz", allow_pickle=False) as archive:
        val_rows = archive["row_index"]
    if np.intersect1d(row_index, val_rows).size:
        raise ValueError("Lignes Validation/Test partagées")
    scores, results = {}, {}
    for name in NAMES:
        model = tf.keras.models.load_model(model_dir / MODEL_FILES[name], compile=False)
        score, timing = timed_scores(model, x)
        scores[name] = score
        results[name] = {"metrics_at_05": validation_metrics(y, score),
                         "inference": timing, "parameters": model.count_params(),
                         "model_bytes": (model_dir / MODEL_FILES[name]).stat().st_size}
        del model
    selected = selection["selected_model"]
    optimized = validation_metrics(y, scores[selected], selection["threshold"])
    figures_dir = reports_dir / "figures"
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    _confusion_plot(axes, [results[NAMES[0]]["metrics_at_05"],
                           results[NAMES[1]]["metrics_at_05"], optimized],
                    ["ANN 1 · 0,5", "ANN 2 · 0,5", f"Sélectionné · {selection['threshold']:.2f}"])
    fig.suptitle("Matrices de confusion — Test figé", y=1.02)
    fig.tight_layout(); fig.savefig(figures_dir / "22_test_confusion_comparison.png", dpi=170, bbox_inches="tight"); plt.close(fig)
    final = {"test_rows": len(y), "class_counts": {"legitimate": int((y==0).sum()),
                                                    "phishing": int((y==1).sum())},
             "selection_sha256_before_test": selection_sha, "selected_model": selected,
             "selected_threshold": selection["threshold"],
             "models": results, "selected_at_optimized_threshold": optimized,
             "input_fingerprints": hashes}
    if file_sha256(selection_path) != selection_sha:
        raise ValueError("Sélection modifiée pendant l'évaluation Test")
    (reports_dir / "06_test_results.json").write_text(json.dumps(final, indent=2) + "\n")
    return final
