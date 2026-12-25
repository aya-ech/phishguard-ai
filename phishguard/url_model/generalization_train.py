"""Entraînement et sélection URL v2; le Test interne reste fermé jusqu'au gel."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    auc, average_precision_score, balanced_accuracy_score, confusion_matrix,
    f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score,
    roc_curve,
)

from phishguard.url_model.ann_baseline import (
    BATCH_SIZE, EPOCHS, LEARNING_RATE, PATIENCE, EpochTimer,
    build_model, configure_cpu,
)
from phishguard.url_model.ann_improved import build_improved_model
from phishguard.url_model.generalization_prepare import (
    HOLDOUT_PATH, MODELS, PROCESSED, REPORTS, file_sha256,
)


SEEDS = (42, 43, 44, 45, 46)
ARCHITECTURES = {"ann1": build_model, "ann2": build_improved_model}
THRESHOLDS = tuple(i / 100 for i in range(1, 100))


def _load_split(name: str, expected_sha: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    path = PROCESSED / f"{name}.npz"
    if file_sha256(path) != expected_sha:
        raise ValueError(f"Empreinte {name} différente de la préparation")
    with np.load(path, allow_pickle=False) as archive:
        x, y, source_mask = (archive[key] for key in ("X", "y", "source_mask"))
    if x.ndim != 2 or x.shape[1] != 30 or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError(f"Features {name} invalides")
    if not (len(x) == len(y) == len(source_mask)) or set(np.unique(y)) != {0, 1}:
        raise ValueError(f"Labels/source {name} invalides")
    return x, y.astype(np.int8), source_mask.astype(np.uint8)


def _train_weights(y: np.ndarray, source_mask: np.ndarray) -> tuple[np.ndarray, dict]:
    """Poids de cellules source/classe appris uniquement à partir de Train."""
    cells = {(bit, label): int(np.count_nonzero(((source_mask & bit) != 0) & (y == label)))
             for bit in (1, 2) for label in (0, 1)}
    if min(cells.values()) == 0:
        raise ValueError("Une source/classe manque dans Train")
    weight = np.zeros(len(y), dtype=np.float64)
    memberships = ((source_mask & 1) != 0).astype(np.int8) + ((source_mask & 2) != 0).astype(np.int8)
    for (bit, label), count in cells.items():
        selected = ((source_mask & bit) != 0) & (y == label)
        weight[selected] += 1.0 / (count * memberships[selected].astype(np.float64))
    weight *= len(weight) / weight.sum()
    if not np.isfinite(weight).all() or np.any(weight <= 0):
        raise ValueError("Poids d'entraînement invalides")
    return weight.astype(np.float32), {
        "policy": "inverse Train source/class count, shared-source membership split equally, mean normalized to 1",
        "cell_counts": {f"{bit}_{label}": count for (bit, label), count in cells.items()},
        "min": float(weight.min()), "median": float(np.median(weight)),
        "max": float(weight.max()), "mean": float(weight.mean()),
    }


def _metrics(y: np.ndarray, score: np.ndarray, threshold: float, *, rank_metrics: bool = True) -> dict:
    predicted = (score >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    result = {
        "threshold": float(threshold), "rows": len(y),
        "legitimate": int(np.count_nonzero(y == 0)), "phishing": int(np.count_nonzero(y == 1)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "macro_f1": float(f1_score(y, predicted, average="macro", zero_division=0)),
        "precision_phishing": float(precision_score(y, predicted, zero_division=0)),
        "recall_phishing": float(recall_score(y, predicted, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    if rank_metrics and set(np.unique(y)) == {0, 1}:
        precision, recall, _ = precision_recall_curve(y, score)
        result.update({"roc_auc": float(roc_auc_score(y, score)),
                       "pr_auc_trapezoid": float(auc(recall, precision)),
                       "average_precision": float(average_precision_score(y, score))})
    return result


def _source_metrics(y: np.ndarray, score: np.ndarray, masks: np.ndarray,
                    threshold: float, *, rank_metrics: bool = True) -> dict:
    return {source: _metrics(y[(masks & bit) != 0], score[(masks & bit) != 0], threshold,
                             rank_metrics=rank_metrics)
            for source, bit in (("PhiUSIIL", 1), ("LegitPhish", 2))}


def _fit_one(architecture: str, seed: int, x_train: np.ndarray, y_train: np.ndarray,
             weights: np.ndarray, x_val: np.ndarray, y_val: np.ndarray) -> tuple[dict, np.ndarray]:
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    model = ARCHITECTURES[architecture]()
    expected_params = 4097 if architecture == "ann1" else 14337
    if model.count_params() != expected_params:
        raise ValueError("Architecture modifiée")
    model_path = MODELS / f"{architecture}_seed{seed}.keras"
    timer = EpochTimer()
    callbacks = [timer,
                 tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE,
                                                  restore_best_weights=True, mode="min"),
                 tf.keras.callbacks.ModelCheckpoint(filepath=model_path, monitor="val_loss",
                                                    save_best_only=True, mode="min")]
    started = perf_counter()
    history_obj = model.fit(x_train, y_train, sample_weight=weights,
                            validation_data=(x_val, y_val),
                            batch_size=BATCH_SIZE, epochs=EPOCHS, shuffle=True,
                            callbacks=callbacks, verbose=0)
    fit_seconds = perf_counter() - started
    history = pd.DataFrame(history_obj.history)
    history.insert(0, "epoch", np.arange(1, len(history) + 1))
    history["epoch_seconds"] = timer.seconds
    history_path = REPORTS / f"{architecture}_seed{seed}_history.csv"
    history.to_csv(history_path, index=False)
    checkpoint = tf.keras.models.load_model(model_path, compile=False)
    score = checkpoint(x_val, training=False).numpy().reshape(-1).astype(np.float32)
    current = model(x_val, training=False).numpy().reshape(-1)
    if not np.allclose(score, current, atol=1e-6, rtol=1e-6):
        raise ValueError("Poids restaurés et checkpoint divergents")
    if not np.isfinite(score).all() or np.any((score < 0) | (score > 1)):
        raise ValueError("Scores sigmoid invalides")
    return {
        "architecture": architecture, "seed": seed, "parameters": expected_params,
        "model_file": model_path.name, "model_sha256": file_sha256(model_path),
        "history_file": history_path.name, "history_sha256": file_sha256(history_path),
        "fit_seconds": fit_seconds, "epochs_run": len(history),
        "best_epoch": int(history["val_loss"].idxmin() + 1),
        "best_val_loss": float(history["val_loss"].min()),
        "model_bytes": model_path.stat().st_size,
        "validation_at_05": _metrics(y_val, score, 0.5),
    }, score


def _threshold_objective(y: np.ndarray, masks: np.ndarray,
                         scores_by_seed: dict[int, np.ndarray], threshold: float) -> dict:
    by_seed = []
    for seed in SEEDS:
        per_source = _source_metrics(y, scores_by_seed[seed], masks, threshold,
                                     rank_metrics=False)
        by_seed.append({key: float(np.mean([per_source[s][key] for s in per_source]))
                        for key in ("macro_f1", "balanced_accuracy", "recall_phishing")})
    return {key: float(np.mean([row[key] for row in by_seed])) for key in by_seed[0]}


def _mean_std(rows: list[dict], key: str) -> dict:
    values = [row[key] for row in rows]
    return {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1))}


def _save_figures(run_rows: dict, scores: dict, y_val: np.ndarray,
                  masks_val: np.ndarray, scan: pd.DataFrame, selection: dict,
                  internal_test: dict) -> None:
    figures = REPORTS / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    for architecture in ARCHITECTURES:
        history = pd.read_csv(REPORTS / f"{architecture}_seed42_history.csv")
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(history["epoch"], history["loss"], label="Train")
        ax.plot(history["epoch"], history["val_loss"], label="Validation")
        ax.set(xlabel="Epoch", ylabel="Binary crossentropy", title=f"{architecture.upper()} v2 — seed 42")
        ax.legend(); fig.tight_layout(); fig.savefig(figures / f"{architecture}_loss.png", dpi=170); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    for architecture in ARCHITECTURES:
        frame = scan.loc[scan.architecture == architecture]
        ax.plot(frame.threshold, frame.macro_f1, label=architecture.upper())
    ax.axvline(selection["threshold"], color="black", linestyle="--", label="Seuil retenu")
    ax.set(xlabel="Seuil Validation", ylabel="Macro-F1 moyen par source et seed",
           title="Choix conjoint architecture et seuil")
    ax.legend(); fig.tight_layout(); fig.savefig(figures / "validation_threshold_scan.png", dpi=170); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    for architecture in ARCHITECTURES:
        values = []
        for source, bit in (("PhiUSIIL", 1), ("LegitPhish", 2)):
            rows = [_metrics(y_val[(masks_val & bit) != 0],
                             scores[architecture][seed][(masks_val & bit) != 0],
                             selection["threshold"], rank_metrics=False)["macro_f1"]
                    for seed in SEEDS]
            values.append((source, float(np.mean(rows)), float(np.std(rows, ddof=1))))
        pos = np.arange(2) + (0 if architecture == "ann1" else 0.34)
        ax.bar(pos, [v[1] for v in values], width=0.32,
               yerr=[v[2] for v in values], label=architecture.upper())
    ax.set(xticks=[0.17, 1.17], xticklabels=["PhiUSIIL", "LegitPhish"],
           ylabel="Macro-F1 Validation", ylim=(0, 1.05), title="Performance par source")
    ax.legend(); fig.tight_layout(); fig.savefig(figures / "validation_by_source.png", dpi=170); plt.close(fig)
    cm = np.array([[internal_test["overall"]["tn"], internal_test["overall"]["fp"]],
                   [internal_test["overall"]["fn"], internal_test["overall"]["tp"]]])
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Légitime", "Phishing"],
           yticklabels=["Légitime", "Phishing"], xlabel="Prédit", ylabel="Réel",
           title="Test interne — modèle sélectionné")
    fig.tight_layout(); fig.savefig(figures / "internal_test_confusion.png", dpi=170); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 6))
    for architecture in ARCHITECTURES:
        fpr, tpr, _ = roc_curve(y_val, scores[architecture][42])
        ax.plot(fpr, tpr, label=f"{architecture.upper()} (seed 42)")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set(xlabel="FPR", ylabel="TPR", title="ROC — Validation")
    ax.legend(); fig.tight_layout(); fig.savefig(figures / "validation_roc.png", dpi=170); plt.close(fig)


def train_and_select() -> dict:
    cpu = configure_cpu()
    meta_path = REPORTS / "10_preparation.json"
    preparation = json.loads(meta_path.read_text())
    fingerprints = preparation["artifact_fingerprints"]
    if file_sha256(HOLDOUT_PATH) != preparation["holdout"]["sha256"]:
        raise ValueError("Holdout modifié après la préparation")
    x_train, y_train, mask_train = _load_split("train", fingerprints["train"])
    x_val, y_val, mask_val = _load_split("val", fingerprints["val"])
    if file_sha256(MODELS / "scaler.joblib") != fingerprints["scaler"]:
        raise ValueError("Scaler v2 modifié")
    weights, weight_info = _train_weights(y_train, mask_train)
    models: dict[str, list[dict]] = {name: [] for name in ARCHITECTURES}
    scores: dict[str, dict[int, np.ndarray]] = {name: {} for name in ARCHITECTURES}
    for architecture in ARCHITECTURES:
        for seed in SEEDS:
            row, score = _fit_one(architecture, seed, x_train, y_train, weights, x_val, y_val)
            row["validation_by_source_at_05"] = _source_metrics(y_val, score, mask_val, 0.5)
            models[architecture].append(row)
            scores[architecture][seed] = score
            print(f"{architecture} seed={seed} epochs={row['epochs_run']} "
                  f"val_macro_f1={row['validation_at_05']['macro_f1']:.5f} "
                  f"seconds={row['fit_seconds']:.1f}", flush=True)
    np.savez_compressed(REPORTS / "validation_scores.npz", **{
        f"{arch}_seed{seed}": score for arch, by_seed in scores.items()
        for seed, score in by_seed.items()})
    scan_rows = []
    for architecture in ARCHITECTURES:
        for threshold in THRESHOLDS:
            scan_rows.append({"architecture": architecture, "threshold": threshold,
                              **_threshold_objective(y_val, mask_val, scores[architecture], threshold)})
    scan = pd.DataFrame(scan_rows)
    scan.to_csv(REPORTS / "validation_threshold_scan.csv", index=False)
    best = max(scan_rows, key=lambda row: (row["macro_f1"], row["balanced_accuracy"],
                                           row["recall_phishing"], -int(row["architecture"][-1]),
                                           -row["threshold"]))
    selected_arch = best["architecture"]
    selected_model = next(row for row in models[selected_arch] if row["seed"] == 42)
    threshold = float(best["threshold"])
    validation_selected = _metrics(y_val, scores[selected_arch][42], threshold)
    validation_sources = _source_metrics(y_val, scores[selected_arch][42], mask_val, threshold)
    comparison = {}
    for architecture, rows in models.items():
        at_05 = [row["validation_at_05"] for row in rows]
        at_selected = [_metrics(y_val, scores[architecture][seed], threshold) for seed in SEEDS]
        source_selected = [_source_metrics(y_val, scores[architecture][seed], mask_val, threshold)
                           for seed in SEEDS]
        comparison[architecture] = {
            "parameters": rows[0]["parameters"],
            "fit_seconds": _mean_std(rows, "fit_seconds"),
            "at_05": {key: _mean_std(at_05, key) for key in
                      ("macro_f1", "balanced_accuracy", "precision_phishing", "recall_phishing",
                       "specificity", "roc_auc", "pr_auc_trapezoid", "average_precision")},
            "at_selected_threshold": {key: _mean_std(at_selected, key) for key in
                                      ("macro_f1", "balanced_accuracy", "precision_phishing",
                                       "recall_phishing", "specificity")},
            "per_source_at_selected_threshold": {
                source: {key: _mean_std([run[source] for run in source_selected], key)
                         for key in ("macro_f1", "balanced_accuracy", "precision_phishing",
                                     "recall_phishing", "specificity")}
                for source in ("PhiUSIIL", "LegitPhish")},
        }
    selection = {
        "experiment": "url_generalization_v2", "selected_architecture": selected_arch,
        "selected_seed": 42, "model_file": selected_model["model_file"],
        "model_sha256": selected_model["model_sha256"], "threshold": threshold,
        "criterion": "mean across seeds and sources of validation macro-F1, then balanced accuracy, recall, simplicity, lower threshold",
        "validation_objective": best, "validation_selected_seed42": validation_selected,
        "validation_sources_seed42": validation_sources,
        "preparation_sha256": file_sha256(meta_path),
        "train_sha256": fingerprints["train"], "val_sha256": fingerprints["val"],
        "test_sha256": fingerprints["test"], "scaler_sha256": fingerprints["scaler"],
        "holdout_sha256": preparation["holdout"]["sha256"],
        "external_test_evaluated": False,
    }
    selection_path = REPORTS / "11_selection.json"
    selection_path.write_text(json.dumps(selection, indent=2) + "\n")
    (MODELS / "selection.json").write_text(json.dumps({"selection_file_sha256": file_sha256(selection_path),
                                                        **selection}, indent=2) + "\n")
    # Première lecture du Test interne après le gel du choix et du seuil.
    if file_sha256(selection_path) != json.loads((MODELS / "selection.json").read_text())["selection_file_sha256"]:
        raise ValueError("Sélection v2 non figée")
    x_test, y_test, mask_test = _load_split("test", fingerprints["test"])
    frozen_model = tf.keras.models.load_model(MODELS / selected_model["model_file"], compile=False)
    if file_sha256(MODELS / selected_model["model_file"]) != selected_model["model_sha256"]:
        raise ValueError("Checkpoint sélectionné modifié")
    test_score = frozen_model(x_test, training=False).numpy().reshape(-1)
    internal_test = {"overall": _metrics(y_test, test_score, threshold),
                     "by_source": _source_metrics(y_test, test_score, mask_test, threshold),
                     "selection_sha256": file_sha256(selection_path),
                     "model_sha256": selected_model["model_sha256"],
                     "test_sha256": fingerprints["test"]}
    (REPORTS / "11_internal_test.json").write_text(json.dumps(internal_test, indent=2) + "\n")
    _save_figures(models, scores, y_val, mask_val, scan, selection, internal_test)
    result = {
        "experiment": "url_generalization_v2", "cpu": cpu,
        "seeds": list(SEEDS), "hyperparameters": {
            "optimizer": "Adam", "learning_rate": LEARNING_RATE,
            "loss": "BinaryCrossentropy", "batch_size": BATCH_SIZE,
            "max_epochs": EPOCHS, "early_stopping_patience": PATIENCE,
            "monitor": "val_loss", "restore_best_weights": True},
        "train_weights": weight_info, "runs": models, "comparison": comparison,
        "selection_sha256": file_sha256(selection_path), "selected_architecture": selected_arch,
        "selected_threshold": threshold, "internal_test_file": "11_internal_test.json",
        "holdout_labels_read": False, "external_test_evaluated": False,
    }
    (REPORTS / "11_training_results.json").write_text(json.dumps(result, indent=2) + "\n")
    if file_sha256(HOLDOUT_PATH) != preparation["holdout"]["sha256"]:
        raise ValueError("Holdout modifié pendant l'entraînement")
    return result


if __name__ == "__main__":
    result = train_and_select()
    print(json.dumps({"selected_architecture": result["selected_architecture"],
                      "selected_threshold": result["selected_threshold"],
                      "comparison": result["comparison"]}, indent=2))
