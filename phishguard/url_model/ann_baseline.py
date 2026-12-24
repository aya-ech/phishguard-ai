"""ANN de référence sur les caractéristiques URL figées de la phase 04.

Ce module ne lit que Train et Validation. Il ne traite aucune URL du dataset et
ne contacte aucun hôte. La sortie sigmoid n'est pas une probabilité calibrée.
"""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    accuracy_score, auc, average_precision_score, confusion_matrix,
    f1_score, precision_recall_curve, precision_score, recall_score,
    roc_auc_score, roc_curve,
)
import tensorflow as tf

from phishguard.url_model.feature_extraction import FEATURE_NAMES
from phishguard.url_model.preprocessing import file_sha256

SEED = 42
EPOCHS = 50
BATCH_SIZE = 256
LEARNING_RATE = 0.001
PATIENCE = 7
EXPECTED_ROWS = {"train": 164759, "val": 35306, "test": 35305}


def npz_array_header(path: Path, key: str):
    """Lit uniquement l'en-tête NPY d'une archive, jamais les valeurs."""
    with ZipFile(path) as archive, archive.open(f"{key}.npy") as stream:
        version = np.lib.format.read_magic(stream)
        reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, _, dtype = reader(stream)
    return shape, dtype


def configure_cpu() -> dict:
    """Fixe la seed et limite les threads pour le CPU local."""
    tf.keras.utils.set_random_seed(SEED)
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    devices = tf.config.list_physical_devices()
    if not devices or any(device.device_type != "CPU" for device in devices):
        raise RuntimeError("La phase 05 exige une exécution CPU uniquement")
    return {"intra_op_threads": 2, "inter_op_threads": 2,
            "devices": [device.name for device in devices]}


def build_model() -> tf.keras.Model:
    """30 -> Dense(64,relu) -> Dense(32,relu) -> Dense(1,sigmoid)."""
    inputs = tf.keras.Input(shape=(30,), name="url_features")
    x = tf.keras.layers.Dense(64, activation="relu", name="dense_64")(inputs)
    x = tf.keras.layers.Dense(32, activation="relu", name="dense_32")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="phishing_score")(x)
    model = tf.keras.Model(inputs, outputs, name="url_ann_baseline")
    assert model.input_shape == (None, 30)
    assert model.output_shape == (None, 1)
    assert model.count_params() == 4097
    return compile_binary_model(model)


def compile_binary_model(model: tf.keras.Model) -> tf.keras.Model:
    """Contrat d'optimisation et de métriques commun aux deux ANN."""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=[tf.keras.metrics.BinaryAccuracy(name="accuracy"),
                 tf.keras.metrics.Precision(name="precision"),
                 tf.keras.metrics.Recall(name="recall"),
                 tf.keras.metrics.AUC(name="roc_auc", curve="ROC"),
                 tf.keras.metrics.AUC(name="pr_auc", curve="PR")],
    )
    return model


def load_frozen_data(processed_dir: Path, model_dir: Path):
    """Charge uniquement Train/Validation ; contrôle manifeste, scaler et ordre."""
    processed_dir, model_dir = Path(processed_dir), Path(model_dir)
    metadata = json.loads((model_dir / "feature_metadata.json").read_text())
    if (metadata["feature_names"] != list(FEATURE_NAMES)
            or metadata["feature_count"] != 30
            or metadata["dtype"] != "float32"
            or metadata["label_convention"] != {"0": "legitimate", "1": "phishing"}
            or metadata["scaler_fit_rows"] != EXPECTED_ROWS["train"]):
        raise ValueError("Métadonnées de phase 04 incompatibles")
    manifest_path = processed_dir / "split_manifest.csv.gz"
    if file_sha256(manifest_path) != metadata["manifest_sha256"]:
        raise ValueError("Empreinte du manifeste de phase 04 invalide")
    scaler = joblib.load(model_dir / "url_standard_scaler.joblib")
    if scaler.n_features_in_ != 30 or scaler.n_samples_seen_ != EXPECTED_ROWS["train"]:
        raise ValueError("Scaler incompatible avec le Train figé")
    arrays = {}
    fingerprints = {"manifest": file_sha256(manifest_path),
                    "scaler": file_sha256(model_dir / "url_standard_scaler.joblib"),
                    "feature_metadata": file_sha256(model_dir / "feature_metadata.json")}
    test_path = processed_dir / "test.npz"
    if (npz_array_header(test_path, "X") != ((EXPECTED_ROWS["test"], 30), np.dtype("float32"))
            or npz_array_header(test_path, "y") != ((EXPECTED_ROWS["test"],), np.dtype("int8"))):
        raise ValueError("En-têtes de l'archive Test incompatibles avec la phase 04")
    fingerprints["test"] = file_sha256(test_path)
    for name in ("train", "val"):
        path = processed_dir / f"{name}.npz"
        fingerprints[name] = file_sha256(path)
        with np.load(path, allow_pickle=False) as archive:
            x, y, row_index = (archive[key] for key in ("X", "y", "row_index"))
        if (x.shape != (EXPECTED_ROWS[name], 30) or x.dtype != np.float32
                or y.shape != (EXPECTED_ROWS[name],) or y.dtype != np.int8
                or row_index.shape != y.shape or not np.isfinite(x).all()
                or set(np.unique(y)) != {0, 1}
                or len(np.unique(row_index)) != len(row_index)):
            raise ValueError(f"Partition {name} invalide")
        arrays[name] = (x, y, row_index)
    if np.intersect1d(arrays["train"][2], arrays["val"][2]).size:
        raise ValueError("Lignes partagées entre Train et Validation")
    return arrays, fingerprints, metadata


def validation_metrics(y: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> dict:
    """Phishing=1 ; PR-AUC trapèzes distincte de l'AP."""
    y = np.asarray(y).reshape(-1)
    scores = np.asarray(scores).reshape(-1)
    if len(y) != len(scores) or set(np.unique(y)) != {0, 1}:
        raise ValueError("Labels de validation invalides")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Scores sigmoid invalides")
    if not 0 < threshold < 1:
        raise ValueError("Seuil hors de (0,1)")
    predicted = (scores >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    precision_curve, recall_curve, _ = precision_recall_curve(y, scores)
    return {"threshold": float(threshold), "accuracy": float(accuracy_score(y, predicted)),
            "precision": float(precision_score(y, predicted, zero_division=0)),
            "recall": float(recall_score(y, predicted, zero_division=0)),
            "f1": float(f1_score(y, predicted, zero_division=0)),
            "specificity": float(tn / (tn + fp)),
            "roc_auc": float(roc_auc_score(y, scores)),
            "pr_auc_trapezoid": float(auc(recall_curve, precision_curve)),
            "average_precision": float(average_precision_score(y, scores)),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


class EpochTimer(tf.keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.seconds: list[float] = []

    def on_epoch_begin(self, epoch, logs=None):
        self._started = perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        self.seconds.append(perf_counter() - self._started)


def save_figures(history: pd.DataFrame, y_val: np.ndarray, scores: np.ndarray,
                 metrics: dict, figures_dir: Path):
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    epochs = history["epoch"].to_numpy()
    for metric, ylabel, filename in (("loss", "Binary crossentropy", "09_baseline_loss.png"),
                                     ("accuracy", "Accuracy", "10_baseline_accuracy.png")):
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(epochs, history[metric], label="Train", linewidth=2, color="#2563eb")
        ax.plot(epochs, history[f"val_{metric}"], label="Validation", linewidth=2, color="#dc2626")
        ax.set(xlabel="Epoch", ylabel=ylabel, title=f"ANN 1 — {ylabel} par epoch")
        ax.legend(); fig.tight_layout(); fig.savefig(figures_dir / filename, dpi=170); plt.close(fig)
    fpr, tpr, _ = roc_curve(y_val, scores)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color="#2563eb", linewidth=2, label=f"ANN 1 · AUC {metrics['roc_auc']:.4f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#64748b", label="Aléatoire")
    ax.set(xlabel="Taux de faux positifs", ylabel="Taux de vrais positifs", title="ROC — Validation")
    ax.legend(); fig.tight_layout(); fig.savefig(figures_dir / "11_baseline_roc.png", dpi=170); plt.close(fig)
    precision, recall, _ = precision_recall_curve(y_val, scores)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(recall, precision, color="#dc2626", linewidth=2,
            label=f"ANN 1 · PR-AUC {metrics['pr_auc_trapezoid']:.4f}")
    ax.axhline(y_val.mean(), linestyle="--", color="#64748b", label="Prévalence phishing")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision–Recall — Validation", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(); fig.tight_layout(); fig.savefig(figures_dir / "12_baseline_pr.png", dpi=170); plt.close(fig)
    counts = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(counts, cmap="Blues")
    ax.grid(False)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{counts[i, j]:,}", ha="center", va="center", fontsize=16,
                    color="white" if counts[i, j] > counts.max() / 2 else "#0f172a")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Légitime", "Phishing"],
           yticklabels=["Légitime", "Phishing"], xlabel="Prédiction", ylabel="Vérité",
           title="Matrice de confusion — Validation, seuil 0,5")
    fig.tight_layout(); fig.savefig(figures_dir / "13_baseline_confusion.png", dpi=170); plt.close(fig)


def train_baseline(processed_dir: Path, model_dir: Path, reports_dir: Path):
    """Entraîne une fois et écrit les résultats sans accéder à Test."""
    cpu = configure_cpu()
    arrays, before_hashes, phase04 = load_frozen_data(processed_dir, model_dir)
    x_train, y_train, _ = arrays["train"]
    x_val, y_val, _ = arrays["val"]
    model = build_model()
    timer = EpochTimer()
    model_path = Path(model_dir) / "ann_baseline.keras"
    callbacks = [timer,
                 tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE,
                                                  restore_best_weights=True, mode="min"),
                 tf.keras.callbacks.ModelCheckpoint(filepath=model_path, monitor="val_loss",
                                                    save_best_only=True, mode="min")]
    started = perf_counter()
    fit = model.fit(x_train, y_train, validation_data=(x_val, y_val),
                    batch_size=BATCH_SIZE, epochs=EPOCHS, shuffle=True,
                    callbacks=callbacks, verbose=2)
    fit_seconds = perf_counter() - started
    history = pd.DataFrame(fit.history)
    history.insert(0, "epoch", np.arange(1, len(history) + 1))
    history["epoch_seconds"] = timer.seconds
    if not np.isfinite(history.select_dtypes(include="number").to_numpy()).all():
        raise ValueError("Historique d'entraînement non fini")
    best_index = int(history["val_loss"].idxmin())
    scores = model(x_val, training=False).numpy().reshape(-1)
    saved = tf.keras.models.load_model(model_path)
    reloaded_scores = saved(x_val, training=False).numpy().reshape(-1)
    max_reload_diff = float(np.max(np.abs(scores - reloaded_scores)))
    if not np.allclose(scores, reloaded_scores, atol=1e-6, rtol=1e-6):
        raise ValueError("Prédictions du modèle rechargé différentes")
    metrics = validation_metrics(y_val, scores)
    majority = np.zeros_like(y_val)  # 0 = classe majoritaire légitime.
    majority_metrics = {"accuracy": float(accuracy_score(y_val, majority)),
                        "precision": 0.0, "recall": 0.0, "f1": 0.0,
                        "specificity": 1.0}
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    history_path = reports_dir / "04_ann_baseline_history.csv"
    history.to_csv(history_path, index=False)
    save_figures(history, y_val, scores, metrics, reports_dir / "figures")
    after_hashes = {"manifest": file_sha256(Path(processed_dir) / "split_manifest.csv.gz"),
                    "scaler": file_sha256(Path(model_dir) / "url_standard_scaler.joblib"),
                    "feature_metadata": file_sha256(Path(model_dir) / "feature_metadata.json"),
                    "test": file_sha256(Path(processed_dir) / "test.npz"),
                    "train": file_sha256(Path(processed_dir) / "train.npz"),
                    "val": file_sha256(Path(processed_dir) / "val.npz")}
    if after_hashes != before_hashes:
        raise ValueError("Un artefact de partitionnement a été modifié")
    best = history.loc[best_index]
    result = {"architecture": [30, 64, 32, 1], "trainable_parameters": model.count_params(),
              "hyperparameters": {"optimizer": "Adam", "learning_rate": LEARNING_RATE,
                                  "loss": "BinaryCrossentropy", "batch_size": BATCH_SIZE,
                                  "max_epochs": EPOCHS, "seed": SEED, "shuffle": True,
                                  "early_stopping_monitor": "val_loss", "patience": PATIENCE,
                                  "restore_best_weights": True,
                                  "checkpoint_monitor": "val_loss", "classification_threshold": 0.5},
              "epochs_run": len(history), "best_epoch": best_index + 1,
              "best_val_loss": float(best["val_loss"]),
              "mean_epoch_seconds": float(np.mean(timer.seconds)),
              "fit_seconds": float(fit_seconds), "epoch_seconds": timer.seconds,
              "best_epoch_history": {key: float(best[key]) for key in history.columns
                                     if key not in ("epoch", "epoch_seconds")},
              "validation_metrics": metrics, "majority_baseline": majority_metrics,
              "reload_max_abs_difference": max_reload_diff,
              "input_fingerprints_before": before_hashes,
              "input_fingerprints_after": after_hashes,
              "model_sha256": file_sha256(model_path),
              "history_sha256": file_sha256(history_path),
              "dataset_sha256": phase04["csv_sha256"],
              "psl_sha256": phase04["psl_sha256"],
              "versions": {"tensorflow": tf.__version__, "keras": tf.keras.__version__,
                           "numpy": np.__version__, "pandas": pd.__version__,
                           "sklearn": sklearn.__version__, "joblib": joblib.__version__},
              "cpu": cpu, "train_rows": len(y_train), "val_rows": len(y_val),
              "test_shape_header_only": [EXPECTED_ROWS["test"], 30],
              "label_convention": phase04["label_convention"]}
    (reports_dir / "04_ann_baseline_results.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
