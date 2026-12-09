"""
XAI-GYN | tests/test_tekrarlanabilirlik.py
Eğitilmiş modeller, raporlanan test tahminlerini aynen üretiyor mu?

Neden var: OpenCV 5'e geçildiğinde Resize'ın yuvarlaması değişti, CLAHE bu farkı büyüttü ve
aynı modelin olasılıkları 0,1'e kadar kaydı (ör. CYL13001: 0,648 → 0,757). Bu test, kütüphane
sürümleri değişince modelin raporlanan sonuçlardan sessizce uzaklaşmasını yakalar.

Referans değerler `sonuclar/test/*_test_tahminler.csv` dosyalarından alındı (Apple M3, torch 2.8.0,
OpenCV 4.13). Tolerans 0,02: farklı işlemci mimarilerinde (ör. GitHub Actions'taki x86_64) kayan nokta
farkları en fazla ~0,003 olasılık oynatıyor; OpenCV 5 kayması ise 0,115'ti. Yani test donanım gürültüsüne
takılmaz ama kütüphane kaymasını yakalar.
"""
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.dataset import DEFAULT_IMAGE_DIR
from src.model import load_checkpoint
from src.preprocess import to_model_input

CKPT = Path(__file__).resolve().parent.parent / "models" / "checkpoints"

REFERANS = {
    "efficientnet": {"CYL02001.JPG": 0.9275, "CYL05001.JPG": 0.6889, "CYL13001.JPG": 0.6480,
                     "LET94001.JPG": 0.9824, "DM_LET51001.JPG": 0.0026},
    "resnet50": {"CYL08001.JPG": 0.8815, "LET94001.JPG": 0.4656, "MOD66001.JPG": 0.3665,
                 "AIS26001.JPG": 0.0143},
}
TOLERANS = {"efficientnet": 0.02, "resnet50": 0.02}


@pytest.mark.parametrize("model_type", list(REFERANS))
def test_model_raporlanan_olasiliklari_uretiyor(model_type):
    path = CKPT / f"{model_type}_best.pth"
    if not path.exists():
        pytest.skip(f"{path.name} yok")
    files = list(REFERANS[model_type])
    if not all((DEFAULT_IMAGE_DIR / f).exists() for f in files):
        pytest.skip("veri seti yok")
    model = load_checkpoint(str(path), device="cpu")
    x = torch.cat([to_model_input(np.array(Image.open(DEFAULT_IMAGE_DIR / f).convert("RGB")), True)
                   for f in files])
    with torch.no_grad():
        p = torch.softmax(model(x), 1)[:, 1].numpy()
    beklenen = np.array([REFERANS[model_type][f] for f in files])
    fark = np.abs(p - beklenen)
    assert fark.max() < TOLERANS[model_type], dict(zip(files, np.round(p, 4)))
