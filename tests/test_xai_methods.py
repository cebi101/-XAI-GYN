"""XAI-GYN | tests/test_xai_methods.py — LIME ve SHAP modüllerinin az örnekle hızlı testi."""
import numpy as np
from PIL import Image

from src.model import XAIGynModel
from src.xai.lime_explain import lime_explain
from src.xai.shap_explain import shap_explain


def _img():
    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(0, 256, (90, 110, 3), dtype=np.uint8))


def test_lime_returns_heatmap():
    m = XAIGynModel(pretrained=False).eval()
    r = lime_explain(m, _img(), num_samples=30, n_segments=20)
    assert "error" not in r, r.get("error")
    assert r["heatmap"].shape == (224, 224)
    assert 0.0 <= r["heatmap"].min() and r["heatmap"].max() <= 1.0
    assert r["image_with_mask"].dtype == np.uint8


def test_shap_returns_importance_map():
    import torch
    m = XAIGynModel(pretrained=False).eval()
    r = shap_explain(m, _img(), background_images=torch.zeros(2, 3, 224, 224), n_evals=3, class_idx=1)
    assert "error" not in r, r.get("error")
    assert r["importance_map"].shape == (224, 224)
    assert r["pred_class_idx"] == 1
