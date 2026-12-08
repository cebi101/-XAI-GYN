"""XAI-GYN | tests/test_segmentation.py — otomatik maske, U-Net ve N/C oranı testleri."""

import cv2
import numpy as np
import pytest
import torch

from src.models.unet import UNet, get_unet_model, predict_mask
from src.segmentation import dice_scores, image_to_tensor, nc_ratio, pseudo_masks, segment, to_label_map


def synthetic_cell(size=128, cell_r=45, nuc_r=12):
    """Açık arka plan, yeşilimsi sitoplazma, ortada koyu mor çekirdek."""
    img = np.full((size, size, 3), (225, 225, 220), np.uint8)
    cv2.circle(img, (size // 2, size // 2), cell_r, (150, 190, 170), -1)
    cv2.circle(img, (size // 2, size // 2), nuc_r, (70, 40, 110), -1)
    return img


class TestPseudoMasks:
    def test_finds_central_nucleus(self):
        img, nuc, cell = pseudo_masks(synthetic_cell())
        ys, xs = np.nonzero(nuc)
        assert len(xs) > 0
        assert abs(xs.mean() - 63.5) < 4 and abs(ys.mean() - 63.5) < 4
        expected = np.pi * 12 ** 2
        assert 0.6 * expected < nuc.sum() < 1.5 * expected

    def test_cell_contains_nucleus(self):
        _, nuc, cell = pseudo_masks(synthetic_cell())
        assert (nuc & ~cell).sum() == 0
        assert cell.sum() > 5 * nuc.sum()

    def test_nc_ratio_follows_nucleus_size(self):
        small = nc_ratio(to_label_map(*pseudo_masks(synthetic_cell(nuc_r=10))[1:]))
        large = nc_ratio(to_label_map(*pseudo_masks(synthetic_cell(nuc_r=25))[1:]))
        assert large > small

    def test_blank_image_does_not_crash(self):
        img, nuc, cell = pseudo_masks(np.full((50, 60, 3), 200, np.uint8))
        assert nuc.shape == (128, 128)


class TestMetrics:
    def test_dice_identity(self):
        lm = to_label_map(*pseudo_masks(synthetic_cell())[1:])
        d = dice_scores(lm, lm)
        assert d["cekirdek"] == 1.0 and d["hucre"] == 1.0

    def test_dice_disjoint(self):
        a = np.zeros((10, 10), np.uint8)
        b = a.copy()
        a[:5] = 2
        b[5:] = 2
        assert dice_scores(a, b)["cekirdek"] == 0.0

    def test_nc_ratio_values(self):
        lm = np.zeros((10, 10), np.uint8)
        lm[2:8, 2:8] = 1
        lm[4:6, 4:6] = 2
        assert nc_ratio(lm) == pytest.approx(4 / 36)
        assert nc_ratio(np.zeros((5, 5), np.uint8)) == 0.0


class TestUNet:
    def test_forward_shape(self):
        m = UNet(3, 3, bilinear=True, base=8).eval()
        assert m(torch.randn(2, 3, 128, 128)).shape == (2, 3, 128, 128)

    def test_checkpoint_roundtrip_and_segment(self, tmp_path):
        m = UNet(3, 3, bilinear=True, base=8).eval()
        path = tmp_path / "unet.pth"
        torch.save({"model_state": m.state_dict(), "n_classes": 3, "base": 8, "bilinear": True}, path)
        loaded = get_unet_model(pretrained_path=str(path))
        x = image_to_tensor(synthetic_cell(90))
        assert torch.allclose(m(x), loaded(x))
        s = segment(loaded, synthetic_cell(90))
        assert s["label_map"].shape == (90, 90) and 0.0 <= s["nc_ratio"] <= 1.0
        assert predict_mask(loaded, x).dtype == np.uint8

    def test_missing_checkpoint_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            get_unet_model(pretrained_path=str(tmp_path / "yok.pth"))
