"""Contrats de comparaison Validation/Test, sans lire les valeurs Test."""

import numpy as np
import pytest

from phishguard.url_model.ann_improved import build_improved_model
from phishguard.url_model.model_comparison import (
    choose_model, evaluate_frozen_test, threshold_scan,
)


def test_improved_architecture_exact():
    model = build_improved_model()
    assert model.input_shape == (None, 30)
    assert model.output_shape == (None, 1)
    assert model.count_params() == 14337
    assert [layer.rate for layer in model.layers if layer.__class__.__name__ == "Dropout"] == [0.3, 0.3]


def test_selection_uses_f1_then_recall_then_precision_then_cost():
    a = {"metrics": {"f1": .9, "recall": .8, "precision": .99},
         "parameters": 4097, "inference": {"median_seconds": .1}}
    b = {"metrics": {"f1": .91, "recall": .7, "precision": .95},
         "parameters": 14337, "inference": {"median_seconds": .2}}
    assert choose_model({"ann_baseline": a, "ann_improved": b}) == "ann_improved"
    b["metrics"]["f1"] = .9
    assert choose_model({"ann_baseline": a, "ann_improved": b}) == "ann_baseline"
    b["metrics"]["recall"] = .8
    b["metrics"]["precision"] = 1.0
    assert choose_model({"ann_baseline": a, "ann_improved": b}) == "ann_improved"
    b["metrics"]["precision"] = .99
    assert choose_model({"ann_baseline": a, "ann_improved": b}) == "ann_baseline"


def test_threshold_grid_and_tie_order():
    y = np.array([0, 0, 1, 1], dtype=np.int8)
    scores = np.array([.1, .8, .2, .9], dtype=np.float32)
    scan, best = threshold_scan(y, scores)
    assert len(scan) == 99
    assert scan.threshold.iloc[0] == .01 and scan.threshold.iloc[-1] == .99
    assert best["f1"] == scan.f1.max()
    assert best["recall"] == scan.loc[scan.f1 == best["f1"], "recall"].max()
    assert best["threshold"] == scan.loc[(scan.f1 == best["f1"]) &
                                       (scan.recall == best["recall"]), "threshold"].min()


def test_test_evaluation_requires_frozen_selection(tmp_path):
    with pytest.raises(FileNotFoundError):
        evaluate_frozen_test(tmp_path, tmp_path, tmp_path)
