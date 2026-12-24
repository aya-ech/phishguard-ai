"""Tests phase 12 sur URL réservées fictives; aucun CSV externe n'est ouvert."""

import numpy as np
import pandas as pd
import pytest

from phishguard.url_model.generalization_external import (
    THRESHOLD, clean_holdout, evaluate_scores, save_figures, verify_separation,
)
from phishguard.url_model.generalization_uncertainty import group_bootstrap


def test_cleaning_keeps_first_same_label_and_excludes_all_conflicts():
    frame = pd.DataFrame({
        "url": ["https://clean.example/a", "HTTPS://CLEAN.EXAMPLE:443/a#fragment",
                "http://conflict.example/", "HTTP://CONFLICT.EXAMPLE:80/#x",
                "invalid-url", "http://attack.example/login",
                "http://other.example/", "http://bad-label.example/"],
        "label": [0, 0, 0, 1, 1, 1, 0, 2],
    })
    cleaned, counts = clean_holdout(frame)
    assert cleaned["url"].tolist() == ["https://clean.example/a",
                                        "http://attack.example/login",
                                        "http://other.example/"]
    assert cleaned["label"].tolist() == [0, 1, 0]
    assert counts["raw_rows"] == 8
    assert counts["invalid_or_missing_label_rows"] == 1
    assert counts["invalid_url_rows"] == 1
    assert counts["conflicting_canonical_keys"] == 1
    assert counts["conflicting_rows_excluded"] == 2
    assert counts["same_label_duplicate_rows_removed"] == 1
    assert counts["evaluated_rows"] == 3


def test_cleaning_rejects_unexpected_schema_and_single_class():
    with pytest.raises(ValueError, match="Colonnes"):
        clean_holdout(pd.DataFrame({"URL": ["https://safe.example/"], "label": [0]}))
    with pytest.raises(ValueError, match="deux classes"):
        clean_holdout(pd.DataFrame({"url": ["https://safe.example/"], "label": [0]}))


def test_separation_checks_canonical_urls_and_domain_groups(tmp_path):
    holdout, _ = clean_holdout(pd.DataFrame({
        "url": ["https://hold.example/a", "https://phish.test/login"],
        "label": [0, 1],
    }))
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame({"canonical_url": ["https://dev.example/"],
                  "group": ["psl:dev.example"]}).to_csv(manifest, index=False)
    assert verify_separation(holdout, manifest)["shared_domain_groups"] == 0
    pd.DataFrame({"canonical_url": ["https://other.example/"],
                  "group": [holdout.loc[0, "group"]]}).to_csv(manifest, index=False)
    with pytest.raises(ValueError, match="Chevauchement"):
        verify_separation(holdout, manifest)
    pd.DataFrame({"canonical_url": [holdout.loc[1, "canonical_url"]],
                  "group": ["psl:unrelated.test"]}).to_csv(manifest, index=False)
    with pytest.raises(ValueError, match="Chevauchement"):
        verify_separation(holdout, manifest)


def test_metrics_threshold_and_domain_bootstrap_are_frozen_and_deterministic():
    y = np.array([0, 0, 1, 1], dtype=np.int8)
    score = np.array([0.10, 0.80, 0.90, 0.40])
    result = evaluate_scores(y, score)
    assert result["threshold"] == THRESHOLD
    assert result["confusion_matrix"] == [[1, 1], [1, 1]]
    assert result["balanced_accuracy"] == 0.5
    assert result["macro_f1"] == 0.5
    assert result["specificity"] == 0.5
    assert result["f1_legitimate"] == 0.5
    groups = np.array(["a", "a", "b", "b"])
    first = group_bootstrap(y, score, groups, THRESHOLD, replicates=30, seed=42)
    assert first == group_bootstrap(y, score, groups, THRESHOLD, replicates=30, seed=42)
    assert first["groups"] == 2
    with pytest.raises(ValueError, match="Labels ou scores"):
        evaluate_scores(y, np.array([0.1, 0.2, np.nan, 0.4]))


def test_aggregate_figures_use_only_fictional_scores(tmp_path):
    y = np.array([0, 0, 1, 1], dtype=np.int8)
    score = np.array([0.1, 0.8, 0.9, 0.4])
    paths = save_figures(y, score, evaluate_scores(y, score), tmp_path)
    assert set(paths) == {"confusion", "roc", "precision_recall", "scores"}
    assert all((tmp_path / f"12_external_{name}.png").is_file() for name in paths)
