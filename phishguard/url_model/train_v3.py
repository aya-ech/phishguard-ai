import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_NUM_INTRAOP_THREADS"] = "2"
os.environ["TF_NUM_INTEROP_THREADS"] = "2"

import json
import time
from pathlib import Path

import joblib
import numpy as np
import tensorflow as tf

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data/processed/urls/v3"
MODELS = ROOT / "models/url/v3"
REPORTS = ROOT / "reports/url/v3"

SEED = 42

SOURCES = {
    1: "PhiUSIIL",
    2: "LegitPhish",
    4: "URL-Phish",
}


def load_split(name):
    with np.load(DATA / f"{name}.npz") as data:
        return {key: data[key] for key in data.files}


def build_model(architecture, input_dim):
    layers = [
        tf.keras.layers.Input(shape=(input_dim,))
    ]

    if architecture == "ann1":
        layers += [
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(32, activation="relu"),
        ]
    else:
        layers += [
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(32, activation="relu"),
        ]

    layers.append(
        tf.keras.layers.Dense(1, activation="sigmoid")
    )

    model = tf.keras.Sequential(layers)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    return model


def source_weights(y, masks):
    weights = np.zeros(len(y), dtype=np.float64)

    memberships = sum(
        ((masks & bit) != 0).astype(int)
        for bit in SOURCES
    )

    assert np.all(memberships > 0)

    for bit in SOURCES:
        for label in (0, 1):
            idx = ((masks & bit) != 0) & (y == label)

            contribution = 1.0 / memberships[idx]
            weights[idx] += (
                contribution / contribution.sum()
            )

    return (weights / weights.mean()).astype(np.float32)


def metrics(y, scores, threshold):
    pred = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    return {
        "macro_f1": float(
            f1_score(y, pred, average="macro")
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y, pred)
        ),
        "recall_phishing": float(tp / (tp + fn)),
        "specificity": float(tn / (tn + fp)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def evaluate_sources(y, scores, masks, threshold):
    results = {}

    for bit, name in SOURCES.items():
        idx = (masks & bit) != 0

        results[name] = metrics(
            y[idx], scores[idx], threshold
        )

    return results


def select_threshold(y, scores, masks):
    best = None
    best_key = None

    for threshold in np.arange(1, 100) / 100:
        results = evaluate_sources(
            y, scores, masks, threshold
        )

        macro = float(np.mean([
            r["macro_f1"] for r in results.values()
        ]))

        balanced = float(np.mean([
            r["balanced_accuracy"]
            for r in results.values()
        ]))

        key = (macro, balanced)

        if best_key is None or key > best_key:
            best_key = key

            best = {
                "threshold": float(threshold),
                "mean_source_macro_f1": macro,
                "mean_source_balanced_accuracy": balanced,
                "per_source": results,
            }

    return best


def main():
    MODELS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    train = load_split("train")
    val = load_split("val")

    names = train["feature_names"].tolist()

    assert names == val["feature_names"].tolist()
    assert "is_https" in names
    assert "has_ip" in names

    variants = {
        "full": names,
        "reduced": [
            name for name in names
            if name not in ("is_https", "has_ip")
        ],
    }

    weights = source_weights(
        train["y"], train["source_mask"]
    )

    results = []

    for variant, features in variants.items():
        indices = [names.index(f) for f in features]

        scaler = StandardScaler()

        X_train = scaler.fit_transform(
            train["X"][:, indices]
        ).astype(np.float32)

        X_val = scaler.transform(
            val["X"][:, indices]
        ).astype(np.float32)

        scaler_file = f"scaler_{variant}.joblib"

        joblib.dump(scaler, MODELS / scaler_file)

        for architecture in ("ann1", "ann2"):
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(SEED)

            name = f"{architecture}_{variant}"

            print(f"\n=== Training {name} ===")

            model = build_model(
                architecture, len(features)
            )

            model_file = f"{name}.keras"

            callbacks = [
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=5,
                    restore_best_weights=True,
                ),
                tf.keras.callbacks.ModelCheckpoint(
                    str(MODELS / model_file),
                    monitor="val_loss",
                    save_best_only=True,
                ),
            ]

            start = time.perf_counter()

            history = model.fit(
                X_train,
                train["y"],
                sample_weight=weights,
                validation_data=(X_val, val["y"]),
                epochs=30,
                batch_size=512,
                callbacks=callbacks,
                verbose=2,
            )

            duration = time.perf_counter() - start

            model = tf.keras.models.load_model(
                MODELS / model_file
            )

            scores = model.predict(
                X_val,
                batch_size=2048,
                verbose=0,
            ).ravel()

            selection = select_threshold(
                val["y"],
                scores,
                val["source_mask"],
            )

            result = {
                "name": name,
                "model_file": model_file,
                "scaler_file": scaler_file,
                "features": features,
                "parameters": model.count_params(),
                "epochs": len(history.history["loss"]),
                "seconds": duration,
                **selection,
            }

            results.append(result)

            with open(
                REPORTS / f"{name}_history.json", "w"
            ) as f:
                json.dump(history.history, f, indent=2)

            print(
                f"{name}: "
                f"Macro-F1 = "
                f"{selection['mean_source_macro_f1']:.6f}"
            )

    best = max(
        results,
        key=lambda r: (
            r["mean_source_macro_f1"],
            r["mean_source_balanced_accuracy"],
        ),
    )

    with open(REPORTS / "training_results.json", "w") as f:
        json.dump(results, f, indent=2)

    with open(MODELS / "selection.json", "w") as f:
        json.dump(best, f, indent=2)

    print("\n=== COMPARAISON VALIDATION ===")

    for r in results:
        print(
            f"\n{r['name']} | "
            f"F1={r['mean_source_macro_f1']:.6f} | "
            f"BA={r['mean_source_balanced_accuracy']:.6f} | "
            f"Threshold={r['threshold']:.2f} | "
            f"Time={r['seconds']:.1f}s"
        )

        for source, m in r["per_source"].items():
            print(
                f"  {source}: "
                f"F1={m['macro_f1']:.4f}, "
                f"Recall={m['recall_phishing']:.4f}, "
                f"Specificity={m['specificity']:.4f}"
            )

    print("\n=== BEST MODEL ===")
    print(best["name"])
    print("Threshold:", best["threshold"])
    print("Features:", len(best["features"]))


if __name__ == "__main__":
    main()