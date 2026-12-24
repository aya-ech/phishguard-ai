"""Contrôles ciblés du nouveau protocole, sans URL réseau ni données privées."""

import joblib
import numpy as np
import pandas as pd
import pytest

from phishguard.url_model.feature_extraction import extract_features
from phishguard.url_model.generalization_prepare import (
    HOLDOUT_PATH, MODELS, PROCESSED, REPORTS, _assign_groups, canonical_url,
    file_sha256, url_keys,
)
from phishguard.url_model.generalization_train import _metrics, _train_weights
from phishguard.url_model.generalization_uncertainty import group_bootstrap


def test_canonical_key_changes_only_documented_components():
    assert canonical_url("HTTPS://WWW.Example.COM:443/a%2Fb?q=1#fragment") == (
        "https://www.example.com/a%2Fb?q=1"
    )
    assert canonical_url("http://bücher.example:80/path") == "http://xn--bcher-kva.example/path"
    assert canonical_url("http://example.com:8080/path") == "http://example.com:8080/path"


def test_group_split_keeps_every_domain_whole_and_is_reproducible():
    groups = np.array(["psl:a.example"] * 4 + ["psl:b.example"] * 3 +
                      [f"psl:{i}.example" for i in range(20)])
    labels = np.array(([0, 1, 0, 1] + [0, 1, 1] + [i % 2 for i in range(20)]), dtype=np.int8)
    sources = np.array(([1, 1, 2, 2] + [1, 2, 2] + [1 if i % 2 else 2 for i in range(20)]),
                       dtype=np.uint8)
    first = _assign_groups(groups, labels, sources)
    assert np.array_equal(first, _assign_groups(groups, labels, sources))
    assert len(set(first[:4])) == len(set(first[4:7])) == 1
    assert set(first).issubset({0, 1, 2})


def test_weights_use_train_cells_and_metrics_keep_legitimate_errors_visible():
    y = np.array([0, 0, 0, 1, 0, 1], dtype=np.int8)
    source = np.array([1, 1, 1, 1, 2, 2], dtype=np.uint8)
    weights, info = _train_weights(y, source)
    assert np.isclose(weights.mean(), 1)
    assert weights[4] > weights[0]
    assert info["cell_counts"] == {"1_0": 3, "1_1": 1, "2_0": 1, "2_1": 1}
    result = _metrics(np.array([0, 0, 1, 1]), np.array([.9, .1, .9, .9]), .5)
    assert (result["tn"], result["fp"], result["fn"], result["tp"]) == (1, 1, 0, 2)
    assert result["specificity"] == .5


def test_domain_bootstrap_is_deterministic_and_counts_groups():
    y = np.array([0, 0, 1, 1, 0, 1], dtype=np.int8)
    score = np.array([.1, .2, .8, .9, .8, .3])
    group = np.array(["a", "a", "a", "a", "b", "b"])
    first = group_bootstrap(y, score, group, .5, replicates=60, seed=42)
    assert first == group_bootstrap(y, score, group, .5, replicates=60, seed=42)
    assert first["groups"] == 2 and first["rows"] == 6
    assert 0 <= first["intervals"]["macro_f1"]["lower_95"] < first["intervals"]["macro_f1"]["upper_95"] <= 1


@pytest.mark.skipif(not (REPORTS / "10_preparation.json").exists(),
                    reason="Artefacts v2 locaux non présents")
def test_prepared_artifacts_keep_holdout_separate_and_scale_from_train():
    import json

    summary = json.loads((REPORTS / "10_preparation.json").read_text())
    assert summary["holdout"]["label_values_read"] is False
    assert file_sha256(HOLDOUT_PATH) == summary["holdout"]["sha256"]
    manifest = pd.read_csv(PROCESSED / "manifest.csv.gz", usecols=["url", "canonical_url", "group", "split"])
    assert not manifest["canonical_url"].duplicated().any()
    group_sets = {name: set(manifest.loc[manifest["split"] == name, "group"])
                  for name in ("train", "val", "test")}
    assert not (group_sets["train"] & group_sets["val"])
    assert not (group_sets["train"] & group_sets["test"])
    assert not (group_sets["val"] & group_sets["test"])
    holdout_urls = pd.read_csv(HOLDOUT_PATH, usecols=["url"], dtype={"url": "string"})["url"]
    holdout_keys = [url_keys(url) for url in holdout_urls]
    external_url = {key for key, _ in holdout_keys if key is not None}
    external_groups = {group for _, group in holdout_keys if group is not None}
    assert not (set(manifest["canonical_url"]) & external_url)
    assert not (set(manifest["group"]) & external_groups)
    scaler = joblib.load(MODELS / "scaler.joblib")
    assert scaler.n_samples_seen_ == summary["splits"]["train"]["rows"]
    with np.load(PROCESSED / "train.npz", allow_pickle=False) as archive:
        x = archive["X"]
        row_index = archive["row_index"]
    for offset in (0, len(x) // 2, len(x) - 1):
        url = manifest.iloc[int(row_index[offset])]["url"]
        raw = np.asarray([tuple(extract_features(url).values())], dtype=np.float32)
        np.testing.assert_allclose(scaler.transform(raw).astype(np.float32)[0], x[offset], atol=1e-5)
