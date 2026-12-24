"""Contrats de l'ANN 1 sans entraînement lourd ni accès au Test."""

from pathlib import Path

import joblib
import numpy as np
import pytest
import tensorflow as tf

from phishguard.url_model.ann_baseline import (
    EXPECTED_ROWS, build_model, load_frozen_data, npz_array_header, validation_metrics,
)
from phishguard.url_model.preprocessing import file_sha256, transform_url


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed/urls"
MODELS = ROOT / "models/url"


def test_exact_architecture_and_parameters():
    model = build_model()
    assert model.input_shape == (None, 30)
    assert model.output_shape == (None, 1)
    assert model.count_params() == 4097
    assert [layer.units for layer in model.layers if isinstance(layer, tf.keras.layers.Dense)] == [64, 32, 1]
    assert [layer.activation.__name__ for layer in model.layers if isinstance(layer, tf.keras.layers.Dense)] == ["relu", "relu", "sigmoid"]


def test_predictions_finite_reload_and_preprocessing_compatibility(tmp_path):
    model = build_model()
    scaler = joblib.load(MODELS / "url_standard_scaler.joblib")
    row = transform_url("https://example.com/path", scaler)
    assert row.shape == (1, 30) and row.dtype == np.float32 and np.isfinite(row).all()
    initial = model(row, training=False).numpy()
    assert initial.shape == (1, 1) and np.isfinite(initial).all()
    assert (initial >= 0).all() and (initial <= 1).all()
    path = tmp_path / "model.keras"
    model.save(path)
    restored = tf.keras.models.load_model(path, compile=False)
    np.testing.assert_allclose(initial, restored(row, training=False).numpy(), rtol=1e-6, atol=1e-6)


def test_validation_metrics_positive_class_and_majority():
    y = np.array([0, 0, 1, 1], dtype=np.int8)
    scores = np.array([0.1, 0.8, 0.2, 0.9], dtype=np.float32)
    metrics = validation_metrics(y, scores)
    assert (metrics["tn"], metrics["fp"], metrics["fn"], metrics["tp"]) == (1, 1, 1, 1)
    assert metrics["accuracy"] == metrics["precision"] == metrics["recall"] == metrics["specificity"] == 0.5
    with pytest.raises(ValueError):
        validation_metrics(y, np.array([0.1, np.nan, 0.2, 0.9]))


def test_frozen_inputs_are_consistent_and_unchanged():
    files = [PROCESSED / "train.npz", PROCESSED / "val.npz",
             PROCESSED / "split_manifest.csv.gz", MODELS / "url_standard_scaler.joblib",
             MODELS / "feature_metadata.json"]
    before = [file_sha256(path) for path in files]
    arrays, hashes, metadata = load_frozen_data(PROCESSED, MODELS)
    assert arrays["train"][0].shape == (EXPECTED_ROWS["train"], 30)
    assert arrays["val"][0].shape == (EXPECTED_ROWS["val"], 30)
    assert set(np.unique(arrays["train"][1])) == set(np.unique(arrays["val"][1])) == {0, 1}
    assert metadata["manifest_sha256"] == hashes["manifest"]
    assert npz_array_header(PROCESSED / "test.npz", "X") == ((EXPECTED_ROWS["test"], 30), np.dtype("float32"))
    assert hashes["test"] == file_sha256(PROCESSED / "test.npz")
    assert before == [file_sha256(path) for path in files]
