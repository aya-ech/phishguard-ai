import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_NUM_INTRAOP_THREADS"] = "2"
os.environ["TF_NUM_INTEROP_THREADS"] = "2"

import json
from pathlib import Path

import joblib
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    f1_score,
    recall_score,
    balanced_accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    average_precision_score,
    RocCurveDisplay,
    PrecisionRecallDisplay,
)

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data/processed/urls/v3"
MODELS = ROOT / "models/url/v3"
REPORTS = ROOT / "reports/url/v3"
FIGURES = REPORTS / "figures"

SOURCES = {
    1: "PhiUSIIL",
    2: "LegitPhish",
    4: "URL-Phish",
}


def evaluate(y, scores, threshold):
    pred = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    return {
        "rows": len(y),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(
            f1_score(y, pred, average="macro")
        ),
        "f1_phishing": float(f1_score(y, pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y, pred)
        ),
        "precision_phishing": float(
            precision_score(y, pred, zero_division=0)
        ),
        "recall_phishing": float(
            recall_score(y, pred)
        ),
        "specificity": float(tn / (tn + fp)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "average_precision": float(
            average_precision_score(y, scores)
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)

    with open(MODELS / "selection.json") as f:
        selection = json.load(f)

    threshold = selection["threshold"]

    with np.load(DATA / "test.npz") as data:
        names = data["feature_names"].tolist()

        indices = [
            names.index(f)
            for f in selection["features"]
        ]

        X = data["X"][:, indices]
        y = data["y"]
        masks = data["source_mask"]

    scaler = joblib.load(
        MODELS / selection["scaler_file"]
    )

    model = tf.keras.models.load_model(
        MODELS / selection["model_file"],
        compile=False,
    )

    X = scaler.transform(X).astype(np.float32)

    scores = model.predict(
        X,
        batch_size=2048,
        verbose=0,
    ).ravel()

    assert len(scores) == len(y)
    assert np.isfinite(scores).all()

    pred = (scores >= threshold).astype(int)

    results = {
        "model": selection["name"],
        "threshold": threshold,
        "features": selection["features"],
        "evaluation_type": "internal_test",
        "global": evaluate(y, scores, threshold),
        "per_source": {},
    }

    for bit, name in SOURCES.items():
        idx = (masks & bit) != 0

        results["per_source"][name] = evaluate(
            y[idx], scores[idx], threshold
        )

    results["mean_source_macro_f1"] = float(
        np.mean([
            m["macro_f1"]
            for m in results["per_source"].values()
        ])
    )

    results["mean_source_balanced_accuracy"] = float(
        np.mean([
            m["balanced_accuracy"]
            for m in results["per_source"].values()
        ])
    )

    # Confusion matrix
    ConfusionMatrixDisplay.from_predictions(
        y,
        pred,
        labels=[0, 1],
        display_labels=["Legitimate", "Phishing"],
        cmap="Blues",
    )

    plt.title("ANN V3 - Internal Test")
    plt.tight_layout()
    plt.savefig(
        FIGURES / "confusion_matrix.png",
        dpi=150,
    )
    plt.close()

    # ROC curve
    RocCurveDisplay.from_predictions(y, scores)
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.title("ROC Curve - ANN V3")
    plt.tight_layout()
    plt.savefig(FIGURES / "roc_curve.png", dpi=150)
    plt.close()

    # Precision-Recall curve
    PrecisionRecallDisplay.from_predictions(y, scores)
    plt.title("Precision-Recall - ANN V3")
    plt.tight_layout()
    plt.savefig(
        FIGURES / "precision_recall.png",
        dpi=150,
    )
    plt.close()

    with open(REPORTS / "test_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n=== FINAL TEST V3 ===")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()