import math

import pytest

from phishguard.url_model import predict_url as module
from phishguard.common.contracts import ModalityResult


def test_artifacts_integrity():
    selection = module._verify_artifacts()

    assert selection["name"] == "ann1_full"
    assert selection["threshold"] == 0.86
    assert len(selection["features"]) == 30


@pytest.mark.parametrize("url", [
    "https://www.google.com/",
    "https://www.github.com/",
    "https://demo.example/path",
    "http://192.0.2.10/login/verify",
])
def test_prediction_contract(url):
    result = module.predict_url(url)

    assert isinstance(result, ModalityResult)
    assert math.isfinite(result.score)
    assert 0 <= result.score <= 1
    assert result.threshold == 0.86
    assert result.model == "ann1_v3_full_uncalibrated"
    assert result.is_stub is False
    assert result.indices == []

    expected = (
        "phishing"
        if result.score >= result.threshold
        else "legitime"
    )

    assert result.label == expected


@pytest.mark.parametrize("url", [
    "",
    "not-a-url",
    "ftp://example.com",
    None,
    123,
])
def test_invalid_url(url):
    with pytest.raises((ValueError, TypeError)):
        module.predict_url(url)


def test_demo_compatibility():
    url = "https://demo.example/path"

    normal = module.predict_url(url)
    demo = module.predict_url(url, demo=True)

    assert normal.score == pytest.approx(demo.score)
    assert normal.label == demo.label


def test_missing_artifact(tmp_path):
    missing = tmp_path / "missing.keras"

    with pytest.raises(module.URLArtifactError):
        module._sha256(missing)


def test_modified_artifact(monkeypatch, tmp_path):
    modified = tmp_path / "modified.keras"
    modified.write_bytes(b"invalid model")

    monkeypatch.setattr(
        module,
        "EXPECTED_HASHES",
        {modified: "0" * 64},
    )

    with pytest.raises(module.URLArtifactError):
        module._verify_artifacts()


def test_model_cache():
    first = module._load_cached()
    second = module._load_cached()

    assert first[0] is second[0]
    assert first[1] is second[1]


def test_threshold_boundary():
    result = ModalityResult(
        score=0.86,
        threshold=0.86,
        model=module.MODEL_NAME,
    )

    assert result.label == "phishing"