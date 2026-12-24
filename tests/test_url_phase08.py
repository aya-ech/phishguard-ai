"""Contrats de l'audit de phase 08, sur données synthétiques réservées."""

import numpy as np
import pandas as pd

from phishguard.url_model.error_analysis import anonymous_example, vector_overlap
from phishguard.url_model.external_evaluation import prepare_external


def test_overlap_counts_and_conflicting_labels():
    matrices = {"train": (np.array([[1, 2], [1, 2], [3, 4]], dtype=np.float32), np.array([0, 0, 1])),
                "val": (np.array([[1, 2], [5, 6]], dtype=np.float32), np.array([1, 0])),
                "test": (np.array([[3, 4]], dtype=np.float32), np.array([1]))}
    found = vector_overlap(matrices)
    assert found["train_val"] == {"shared_unique_vectors": 1, "train_rows_affected": 2,
                                  "val_rows_affected": 1,
                                  "shared_vectors_with_cross_partition_label_conflict": 1}
    assert found["val_test"]["shared_unique_vectors"] == 0


def test_external_exclusion_order_and_label_conversion():
    internal = pd.DataFrame({"URL": ["https://www.example.com/a", "http://old.example.net/"],
                             "label": [1, 0]})
    external = pd.DataFrame({"URL": ["https://www.example.com/a", "https://x.example.com/b",
                                      "https://a.example.test/", "https://a.example.test/",
                                      "http://b.example.test/", "http://b.example.test/",
                                      "https://clean.example.org/", "bad url", None],
                             "label": [1, 0, 1, 1, 0, 1, 0, 1, 1]})
    cleaned, counts = prepare_external(external, internal)
    assert counts["missing_rows_excluded"] == 1
    assert counts["invalid_url_rows_excluded"] == 1
    assert counts["conflicting_urls_excluded"] == 1
    assert counts["duplicate_rows_excluded"] == 1
    assert counts["phiusiil_exact_url_overlap_excluded"] == 1
    assert counts["phiusiil_domain_overlap_excluded"] == 1
    assert counts["remaining_rows"] == 2
    assert cleaned["label"].tolist() == [0, 1]


def test_anonymous_error_example_contains_no_original_host_or_path():
    item = anonymous_example("https://secret.example.test/private/login?token=abc", 17, .49)
    serialized = str(item)
    assert "secret" not in serialized and "private" not in serialized
    assert "token" not in serialized and "://" not in serialized
    assert item["score_sigmoid"] == .49
