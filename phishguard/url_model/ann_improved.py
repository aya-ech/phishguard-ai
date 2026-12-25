"""Entraînement de l'ANN 2 sur les mêmes partitions figées que l'ANN 1."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from phishguard.url_model.ann_baseline import (
    BATCH_SIZE, EPOCHS, LEARNING_RATE, PATIENCE, SEED, EpochTimer,
    compile_binary_model, configure_cpu, load_frozen_data, validation_metrics,
)
from phishguard.url_model.preprocessing import file_sha256


def build_improved_model() -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(30,), name="url_features")
    x = tf.keras.layers.Dense(128, activation="relu", name="dense_128")(inputs)
    x = tf.keras.layers.Dropout(0.3, name="dropout_1")(x)
    x = tf.keras.layers.Dense(64, activation="relu", name="dense_64")(x)
    x = tf.keras.layers.Dropout(0.3, name="dropout_2")(x)
    x = tf.keras.layers.Dense(32, activation="relu", name="dense_32")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="phishing_score")(x)
    model = tf.keras.Model(inputs, outputs, name="url_ann_improved")
    if model.input_shape != (None, 30) or model.output_shape != (None, 1) or model.count_params() != 14337:
        raise ValueError("Architecture ANN 2 inattendue")
    return compile_binary_model(model)


def save_training_figures(history: pd.DataFrame, figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    for metric, ylabel, filename in (("loss", "Binary crossentropy", "14_improved_loss.png"),
                                     ("accuracy", "Accuracy", "15_improved_accuracy.png")):
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(history.epoch, history[metric], label="Train", color="#2563eb", linewidth=2)
        ax.plot(history.epoch, history[f"val_{metric}"], label="Validation", color="#dc2626", linewidth=2)
        ax.set(xlabel="Epoch", ylabel=ylabel, title=f"ANN 2 — {ylabel} par epoch")
        ax.legend()
        fig.tight_layout()
        fig.savefig(figures_dir / filename, dpi=170)
        plt.close(fig)


def train_improved(processed_dir: Path, model_dir: Path, reports_dir: Path) -> dict:
    """Entraîne ANN 2 ; ne charge jamais les valeurs Test ni ne touche ANN 1."""
    processed_dir, model_dir, reports_dir = map(Path, (processed_dir, model_dir, reports_dir))
    cpu = configure_cpu()
    arrays, input_hashes, metadata = load_frozen_data(processed_dir, model_dir)
    baseline_results_path = reports_dir / "04_ann_baseline_results.json"
    baseline_results = json.loads(baseline_results_path.read_text())
    baseline_path = model_dir / "ann_baseline.keras"
    baseline_hash = file_sha256(baseline_path)
    if baseline_hash != baseline_results["model_sha256"]:
        raise ValueError("L'empreinte ANN 1 diffère de la phase 05")
    if input_hashes != baseline_results["input_fingerprints_after"]:
        raise ValueError("Les partitions ou le scaler diffèrent de la phase 05")
    x_train, y_train, _ = arrays["train"]
    x_val, y_val, _ = arrays["val"]
    model = build_improved_model()
    timer = EpochTimer()
    model_path = model_dir / "ann_improved.keras"
    callbacks = [timer,
                 tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE,
                                                  restore_best_weights=True, mode="min"),
                 tf.keras.callbacks.ModelCheckpoint(filepath=model_path, monitor="val_loss",
                                                    save_best_only=True, mode="min")]
    started = perf_counter()
    fitted = model.fit(x_train, y_train, validation_data=(x_val, y_val),
                       epochs=EPOCHS, batch_size=BATCH_SIZE, shuffle=True,
                       callbacks=callbacks, verbose=2)
    fit_seconds = perf_counter() - started
    history = pd.DataFrame(fitted.history)
    history.insert(0, "epoch", np.arange(1, len(history) + 1))
    history["epoch_seconds"] = timer.seconds
    if not np.isfinite(history.select_dtypes(include="number").to_numpy()).all():
        raise ValueError("Historique ANN 2 non fini")
    best_index = int(history.val_loss.idxmin())
    scores = model(x_val, training=False).numpy().reshape(-1)
    reloaded = tf.keras.models.load_model(model_path)
    reloaded_scores = reloaded(x_val, training=False).numpy().reshape(-1)
    reload_difference = float(np.max(np.abs(scores - reloaded_scores)))
    if not np.allclose(scores, reloaded_scores, rtol=1e-6, atol=1e-6):
        raise ValueError("Le checkpoint ANN 2 ne reproduit pas les scores")
    metrics = validation_metrics(y_val, scores)
    reports_dir.mkdir(parents=True, exist_ok=True)
    history_path = reports_dir / "05_ann_improved_history.csv"
    history.to_csv(history_path, index=False)
    save_training_figures(history, reports_dir / "figures")
    after_hashes = {key: file_sha256(path) for key, path in {
        "manifest": processed_dir / "split_manifest.csv.gz",
        "scaler": model_dir / "url_standard_scaler.joblib",
        "feature_metadata": model_dir / "feature_metadata.json",
        "test": processed_dir / "test.npz",
        "train": processed_dir / "train.npz",
        "val": processed_dir / "val.npz",
    }.items()}
    if after_hashes != input_hashes or file_sha256(baseline_path) != baseline_hash:
        raise ValueError("Un artefact figé a été modifié pendant ANN 2")
    best = history.loc[best_index]
    result = {
        "architecture": [30, 128, "Dropout(0.3)", 64, "Dropout(0.3)", 32, 1],
        "trainable_parameters": model.count_params(),
        "hyperparameters": {"optimizer": "Adam", "learning_rate": LEARNING_RATE,
                            "loss": "BinaryCrossentropy", "batch_size": BATCH_SIZE,
                            "max_epochs": EPOCHS, "seed": SEED, "shuffle": True,
                            "early_stopping_monitor": "val_loss", "patience": PATIENCE,
                            "restore_best_weights": True, "checkpoint_monitor": "val_loss",
                            "classification_threshold": 0.5, "dropout_rate": 0.3},
        "epochs_run": len(history), "best_epoch": best_index + 1,
        "best_val_loss": float(best.val_loss),
        "mean_epoch_seconds": float(np.mean(timer.seconds)),
        "fit_seconds": float(fit_seconds), "epoch_seconds": timer.seconds,
        "best_epoch_history": {key: float(best[key]) for key in history.columns
                               if key not in ("epoch", "epoch_seconds")},
        "validation_metrics": metrics,
        "reload_max_abs_difference": reload_difference,
        "input_fingerprints_before": input_hashes,
        "input_fingerprints_after": after_hashes,
        "baseline_model_sha256_before_after": baseline_hash,
        "model_sha256": file_sha256(model_path),
        "history_sha256": file_sha256(history_path),
        "model_bytes": model_path.stat().st_size,
        "baseline_model_bytes": baseline_path.stat().st_size,
        "versions": {"tensorflow": tf.__version__, "keras": tf.keras.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__},
        "cpu": cpu, "train_rows": len(y_train), "val_rows": len(y_val),
        "dataset_sha256": metadata["csv_sha256"], "psl_sha256": metadata["psl_sha256"],
    }
    (reports_dir / "05_ann_improved_results.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
