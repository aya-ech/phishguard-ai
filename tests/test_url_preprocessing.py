"""Tests du pipeline URL avec des URL fictives, sans trafic réseau."""

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from phishguard.url_model.feature_extraction import FEATURE_NAMES, extract_features_batch
from phishguard.url_model.preprocessing import (
    assign_group_splits, clean_copy, convert_labels, preprocess_splits,
    registrable_domain_group, transform_url,
)


def test_label_conversion_and_rejection():
    np.testing.assert_array_equal(convert_labels(np.array([0, 1, 0])), [1, 0, 1])
    with pytest.raises(ValueError):
        convert_labels(np.array([0, 2]))


def test_cleaning_preserves_alignment_and_excludes_all_conflicts():
    frame = pd.DataFrame({"URL": ["https://a.example.com/", "https://a.example.com/",
                                  "https://b.example.org/", "https://b.example.org/",
                                  "https://c.example.net/"], "label": [0, 0, 0, 1, 1]})
    matrix = np.arange(5 * len(FEATURE_NAMES), dtype=np.float32).reshape(5, -1)
    cleaned, output, stats = clean_copy(frame, matrix, np.arange(5))
    assert stats == {"duplicate_rows_removed": 1, "conflicting_urls": 1,
                     "conflicting_rows_excluded": 2}
    assert cleaned.row_index.tolist() == [0, 4]
    assert cleaned.label.tolist() == [1, 0]
    np.testing.assert_array_equal(output, matrix[[0, 4]])


def test_domain_groups_use_registrable_boundary_and_ip_policy():
    assert registrable_domain_group("https://a.example.co.uk/x") == "psl:example.co.uk"
    assert registrable_domain_group("http://b.example.co.uk/y") == "psl:example.co.uk"
    assert registrable_domain_group("https://a.github.io/") == "psl:a.github.io"
    assert registrable_domain_group("https://b.github.io/") == "psl:b.github.io"
    assert registrable_domain_group("http://127.0.0.1/") == "ip:127.0.0.1"
    assert registrable_domain_group("https://a.unknownsuffix/") == "unknown:a.unknownsuffix"
    assert registrable_domain_group("https://A.Example.COM/") == "psl:example.com"


def test_split_reproducible_group_exclusive_and_two_classes():
    # 60 groupes, dont un mixte ; chaque URL est associée à un seul groupe.
    groups = np.repeat([f"psl:g{i}.example" for i in range(60)], 4)
    labels = np.repeat([i % 2 for i in range(60)], 4).astype(np.int8)
    labels[0] = 1
    codes = assign_group_splits(groups, labels)
    np.testing.assert_array_equal(codes, assign_group_splits(groups, labels))
    for i in range(3):
        assert set(np.unique(labels[codes == i])) == {0, 1}
        for j in range(i + 1, 3):
            assert not set(groups[codes == i]) & set(groups[codes == j])
    assert len(set(codes[:4])) == 1


def test_scaler_fit_train_only_reload_and_inference(tmp_path):
    urls = ["https://a.example.com/login", "http://b.example.org/x",
            "https://c.example.net/path?a=1", "http://d.example.edu/",
            "https://e.example.info/", "http://f.example.co.uk/z"]
    matrix = extract_features_batch(urls)
    codes = np.array([0, 0, 0, 0, 1, 2], dtype=np.int8)
    scaler, transformed = preprocess_splits(matrix, codes)
    assert len(FEATURE_NAMES) == 30
    assert all(x.dtype == np.float32 and np.isfinite(x).all() for x in transformed)
    np.testing.assert_allclose(scaler.mean_, matrix[:4].mean(axis=0), atol=1e-5)
    np.testing.assert_allclose(transformed[0], scaler.transform(matrix[:4]).astype(np.float32))
    # Une valeur extrême en validation ne doit modifier ni moyenne ni échelle.
    changed = matrix.copy()
    changed[4:] *= 1000
    other, _ = preprocess_splits(changed, codes)
    np.testing.assert_array_equal(other.mean_, scaler.mean_)
    np.testing.assert_array_equal(other.scale_, scaler.scale_)
    path = tmp_path / "scaler.joblib"
    joblib.dump(scaler, path)
    restored = joblib.load(path)
    np.testing.assert_array_equal(restored.mean_, scaler.mean_)
    np.testing.assert_allclose(transform_url(urls[0], restored), transformed[0][0:1])
    with pytest.raises(ValueError):
        transform_url(urls[0], restored, tuple(reversed(FEATURE_NAMES)))


def test_non_finite_rejected():
    matrix = np.zeros((3, 30), dtype=np.float32)
    matrix[0, 0] = np.nan
    with pytest.raises(ValueError):
        clean_copy(pd.DataFrame({"URL": ["a", "b", "c"], "label": [0, 1, 0]}),
                   matrix, np.arange(3))
