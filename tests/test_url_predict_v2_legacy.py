"""Tests unitaires de l'API URL expérimentale, sans modèles ni CSV réels."""

import json

import numpy as np
import pytest

from phishguard.common.contracts import ModalityResult
from phishguard.url_model import predict_url_v2 as module
from phishguard.url_model.feature_extraction import FEATURE_NAMES


class FakeScaler:
    n_features_in_ = 30
    n_samples_seen_ = 3
    mean_ = np.zeros(30)
    scale_ = np.ones(30)

    def transform(self, row):
        assert row.shape == (1, 30) and row.dtype == np.float32
        return row


class FakeTensor:
    def __init__(self, value):
        self.value = value

    def numpy(self):
        return self.value


class FakeModel:
    def __init__(self, value):
        self.value = value

    def __call__(self, row, *, training):
        assert row.shape == (1, 30) and training is False
        return FakeTensor(self.value)


def fake_preparation():
    return {"scaler_fit_rows": 3, "scaler_mean": [0.0] * 30,
            "scaler_scale": [1.0] * 30}


def test_default_refuses_scoring_before_loading(monkeypatch):
    monkeypatch.setattr(module, "_verify_artifacts", lambda: pytest.fail("Chargement interdit"))
    with pytest.raises(module.URLModelDisabledError, match="désactivé"):
        module.predict_url("https://safe.example/")


@pytest.mark.parametrize("url", ["", "not-a-url", "ftp://safe.example/", "https://safe.example/a b"])
def test_demo_rejects_invalid_url_before_model_loading(url, monkeypatch):
    monkeypatch.setattr(module, "_verify_artifacts", lambda: pytest.fail("Chargement interdit"))
    with pytest.raises(ValueError):
        module.predict_url(url, demo=True)


@pytest.mark.parametrize(("score", "label"), [(0.50, "legitime"), (0.61, "phishing")])
def test_demo_returns_uncalibrated_experimental_modality_result(score, label, monkeypatch):
    monkeypatch.setattr(module, "_verify_artifacts", fake_preparation)
    monkeypatch.setattr(module, "_load_cached", lambda: (FakeScaler(), FakeModel([[score]])))
    result = module.predict_url("https://safe.example/path", demo=True)
    assert isinstance(result, ModalityResult)
    assert result.score == pytest.approx(score)
    assert result.threshold == 0.53 and result.label == label
    assert result.model == module.MODEL_NAME and "experimental_uncalibrated" in result.model
    assert result.indices == [] and result.is_stub is False


@pytest.mark.parametrize("value", [[[float("nan")]], [[1.2]], [[0.1, 0.2]]])
def test_demo_rejects_invalid_model_output(value, monkeypatch):
    monkeypatch.setattr(module, "_verify_artifacts", fake_preparation)
    monkeypatch.setattr(module, "_load_cached", lambda: (FakeScaler(), FakeModel(value)))
    with pytest.raises(module.URLArtifactError):
        module.predict_url("https://safe.example/path", demo=True)


def test_missing_and_changed_artifact_raise_clear_errors(tmp_path):
    path = tmp_path / "missing.keras"
    with pytest.raises(module.URLArtifactError, match="manquant"):
        module._sha256(path)
    path.write_bytes(b"fictional model")
    with pytest.raises(module.URLArtifactError, match="SHA-256"):
        module._require_hash(path, "0" * 64)


def test_frozen_metadata_checks_use_only_fictional_artifacts(tmp_path, monkeypatch):
    model = tmp_path / "ann2_seed42.keras"
    scaler = tmp_path / "scaler.joblib"
    psl = tmp_path / "public_suffix_list.dat"
    extractor = tmp_path / "feature_extraction.py"
    for path, content in ((model, b"fake-model"), (scaler, b"fake-scaler"),
                          (psl, b"fake-psl"), (extractor, b"fake-extractor")):
        path.write_bytes(content)
    preparation = {
        "feature_count": 30, "feature_names": list(FEATURE_NAMES),
        "label_convention": {"0": "legitimate", "1": "phishing"},
        "source_fingerprints": {"psl": module._sha256(psl)},
    }
    preparation_path = tmp_path / "10_preparation.json"
    preparation_path.write_text(json.dumps(preparation))
    selection = {
        "selected_architecture": "ann2", "selected_seed": 42,
        "model_file": model.name, "threshold": 0.53,
        "preparation_sha256": module._sha256(preparation_path),
        "model_sha256": module._sha256(model),
        "scaler_sha256": module._sha256(scaler),
    }
    selection_path = tmp_path / "11_selection.json"
    selection_path.write_text(json.dumps(selection))
    for name, value in (("MODEL_PATH", model), ("SCALER_PATH", scaler),
                        ("PSL_PATH", psl), ("EXTRACTOR_PATH", extractor),
                        ("PREPARATION_PATH", preparation_path),
                        ("SELECTION_PATH", selection_path),
                        ("EXPECTED_SELECTION_SHA256", module._sha256(selection_path)),
                        ("EXPECTED_EXTRACTOR_SHA256", module._sha256(extractor))):
        monkeypatch.setattr(module, name, value)
    assert module._verify_artifacts() == preparation
    model.write_bytes(b"modified")
    with pytest.raises(module.URLArtifactError, match="SHA-256"):
        module._verify_artifacts()
