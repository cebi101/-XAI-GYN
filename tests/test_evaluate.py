"""XAI-GYN | tests/test_evaluate.py — metrik hesaplarının elle doğrulanabilir örneklerle testi."""

import numpy as np
import pytest

from src.evaluate import bootstrap_ci, compute_metrics, per_subclass_accuracy, youden_threshold


def test_metrics_known_example():
    # 4 benign (1'i yanlış), 6 malign (2'si yanlış)
    y = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    p = [0.1, 0.2, 0.3, 0.7, 0.9, 0.8, 0.6, 0.55, 0.4, 0.2]
    m = compute_metrics(y, p, threshold=0.5)
    assert m["confusion_matrix"] == [[3, 1], [2, 4]]
    assert m["accuracy"] == pytest.approx(0.7)
    assert m["sensitivity"] == pytest.approx(4 / 6)
    assert m["specificity"] == pytest.approx(3 / 4)
    assert m["f1_malign"] == pytest.approx(2 * 0.8 * (4 / 6) / (0.8 + 4 / 6))


def test_perfect_auc():
    m = compute_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert m["auc_roc"] == 1.0 and m["accuracy"] == 1.0


def test_youden_threshold_separates():
    y = [0, 0, 0, 1, 1, 1]
    p = [0.1, 0.2, 0.35, 0.4, 0.8, 0.9]
    t = youden_threshold(y, p)
    assert 0.35 < t <= 0.4
    assert compute_metrics(y, p, t)["accuracy"] == 1.0


def test_bootstrap_interval_contains_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    p = np.clip(y * 0.6 + rng.random(200) * 0.5, 0, 1)
    est = compute_metrics(y, p)["accuracy"]
    lo, hi = bootstrap_ci(y, p, n_boot=200)["accuracy"]
    assert lo <= est <= hi


def test_per_subclass():
    out = per_subclass_accuracy(["A", "A", "B"], [1, 1, 0], [0.9, 0.1, 0.2])
    assert out["A"]["oran"] == 0.5 and out["B"]["oran"] == 1.0
