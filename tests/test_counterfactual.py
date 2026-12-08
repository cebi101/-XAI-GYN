"""
XAI-GYN | tests/test_counterfactual.py
Karşı-olgusal analiz testleri. Davranışı önceden bilinen sahte bir model ile
kararın değiştiği şiddetin doğru bulunduğu doğrulanır.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.preprocess import MEAN, STD
from src.xai.counterfactual import (
    LEVELS, PERTURBATIONS, counterfactual_analysis, plot_counterfactual_curves, simulate_image_change,
)


class BrightnessModel(nn.Module):
    """Ortalama parlaklık 150 gri seviyenin altındaysa malign, üstündeyse benign der."""

    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))
        self.meta = {"use_clahe": False, "threshold": 0.5}
        self.m_ref = float(np.mean([(150 / 255 - MEAN[c]) / STD[c] for c in range(3)]))

    def forward(self, x):
        m = x.mean(dim=(1, 2, 3))
        malign_logit = -40.0 * (m - self.m_ref) + self.dummy
        return torch.stack([torch.zeros_like(malign_logit), malign_logit], dim=1)


def gray(v, h=40, w=30):
    return np.full((h, w, 3), v, np.uint8)


class TestPerturbations:
    @pytest.mark.parametrize("p", PERTURBATIONS, ids=lambda p: p.key)
    def test_level_zero_is_identity(self, p):
        img = np.random.default_rng(0).integers(0, 256, (32, 32, 3), dtype=np.uint8)
        assert np.array_equal(p.fn(img, 0.0), img)

    @pytest.mark.parametrize("p", PERTURBATIONS, ids=lambda p: p.key)
    def test_shape_dtype(self, p):
        img = np.random.default_rng(1).integers(0, 256, (20, 25, 3), dtype=np.uint8)
        out = p.fn(img, 0.7)
        assert out.shape == img.shape and out.dtype == np.uint8

    def test_blur_reduces_detail(self):
        img = np.random.default_rng(2).integers(0, 256, (64, 64, 3), dtype=np.uint8)
        assert simulate_image_change(img, "bulaniklik", 1.0).std() < img.std()

    def test_contrast_decrease_reduces_spread(self):
        img = np.random.default_rng(3).integers(0, 256, (64, 64, 3), dtype=np.uint8)
        assert simulate_image_change(img, "kontrast_azalis", 0.5).std() < img.std()

    def test_old_api_names(self):
        img = gray(100)
        assert simulate_image_change(img, "brightness", 0.5).mean() == pytest.approx(150, abs=1)

    def test_unknown_type(self):
        with pytest.raises(ValueError):
            simulate_image_change(gray(10), "renk", 0.5)


class TestCounterfactualAnalysis:
    def test_finds_correct_flip_level(self):
        model = BrightnessModel().eval()
        r = counterfactual_analysis(model, gray(100))
        assert r["baslangic"]["sinif"] == "Malign"
        # 100 + 100*s > 150  ->  ilk kademe s = 0.6 (s = 0.5'te olasılık tam 0.5, sınıf değişmez)
        assert r["egriler"]["parlaklik_artis"]["karar_degisim_seviyesi"] == pytest.approx(0.6)
        for k in ("parlaklik_azalis", "bulaniklik", "kontrast_azalis", "kontrast_artis"):
            assert r["egriler"][k]["karar_degisim_seviyesi"] is None
        assert r["dayaniklilik"] == pytest.approx(4 / 5)
        assert r["en_kucuk_degisim"]["anahtar"] == "parlaklik_artis"
        assert r["cf_image"] is not None and r["cf_image"].mean() > 150
        assert "Malign → Benign" in r["metin"]

    def test_curves_have_all_levels(self):
        r = counterfactual_analysis(BrightnessModel().eval(), gray(100))
        for c in r["egriler"].values():
            assert len(c["seviyeler"]) == len(LEVELS) == len(c["malign_olasiligi"])

    def test_benign_to_malign_direction(self):
        r = counterfactual_analysis(BrightnessModel().eval(), gray(200))
        assert r["baslangic"]["sinif"] == "Benign"
        assert r["egriler"]["parlaklik_azalis"]["karar_degisim_seviyesi"] is not None
        assert "Benign → Malign" in r["metin"]

    def test_plot_returns_png(self):
        r = counterfactual_analysis(BrightnessModel().eval(), gray(100))
        assert plot_counterfactual_curves(r)[:4] == b"\x89PNG"
