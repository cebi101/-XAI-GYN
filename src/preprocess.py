"""
XAI-GYN | src/preprocess.py
Pap smear hücre görüntüleri için ön işleme ve veri artırma (augmentation).

Akış (eğitim):  Resize(224) -> CLAHE -> rastgele artırma -> Normalize -> Tensor
Akış (test/web): Resize(224) -> CLAHE -> Normalize -> Tensor

CLAHE (Contrast Limited Adaptive Histogram Equalization) yalnızca LAB renk
uzayının L (parlaklık) kanalına uygulanır; böylece boyanın rengi bozulmadan
çekirdek–sitoplazma sınırı belirginleşir.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2

# ─────────────────────────────────────
# Sabitler
# ─────────────────────────────────────
IMAGE_SIZE = 224                       # EfficientNet-B0 / ResNet50 girdi boyutu
MEAN = [0.485, 0.456, 0.406]           # ImageNet ortalaması
STD = [0.229, 0.224, 0.225]            # ImageNet standart sapması
CLAHE_CLIP = 2.0
CLAHE_GRID = (8, 8)


# ─────────────────────────────────────
# CLAHE
# ─────────────────────────────────────
def apply_clahe(image_bgr: np.ndarray, clip_limit: float = CLAHE_CLIP) -> np.ndarray:
    """BGR (OpenCV) görüntüye CLAHE uygular. Çıktı: BGR uint8."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a, b = cv2.split(lab)
    l_channel = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=CLAHE_GRID).apply(l_channel)
    return cv2.cvtColor(cv2.merge((l_channel, a, b)), cv2.COLOR_LAB2BGR)


def apply_clahe_rgb(image_rgb: np.ndarray, clip_limit: float = CLAHE_CLIP, **_) -> np.ndarray:
    """RGB görüntüye CLAHE uygular (Albumentations zinciri RGB çalışır). Çıktı: RGB uint8."""
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    l_channel, a, b = cv2.split(lab)
    l_channel = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=CLAHE_GRID).apply(l_channel)
    return cv2.cvtColor(cv2.merge((l_channel, a, b)), cv2.COLOR_LAB2RGB)


def apply_denoising(image_bgr: np.ndarray) -> np.ndarray:
    """3x3 Gauss bulanıklığı ile hafif gürültü giderme."""
    return cv2.GaussianBlur(image_bgr, (3, 3), 0)


def preprocess_image(image_path: str, size: int = IMAGE_SIZE) -> np.ndarray:
    """
    Tek bir görüntüyü diskten okur, CLAHE + gürültü giderme uygular, yeniden boyutlar.
    Görselleştirme / rapor için kullanılır. Döndürür: RGB uint8 [size, size, 3]
    """
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Görüntü bulunamadı: {image_path}")
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
    img = apply_denoising(apply_clahe(img))
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ─────────────────────────────────────
# Albumentations zincirleri
# ─────────────────────────────────────
def _base(use_clahe: bool, size: int):
    steps = [A.Resize(size, size, interpolation=cv2.INTER_LINEAR)]
    if use_clahe:
        steps.append(A.Lambda(image=apply_clahe_rgb, name="clahe_rgb", p=1.0))
    return steps


def get_train_transform(use_clahe: bool = True, size: int = IMAGE_SIZE) -> A.Compose:
    """Eğitim: CLAHE + rastgele geometrik ve renk artırmaları."""
    return A.Compose(_base(use_clahe, size) + [
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Affine(translate_percent=(-0.05, 0.05), scale=(0.9, 1.1), rotate=(-20, 20),
                 border_mode=cv2.BORDER_REFLECT_101, p=0.5),
        A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03, p=0.5),
        A.GaussianBlur(blur_limit=(3, 5), p=0.1),
        A.GaussNoise(p=0.15),
        A.Normalize(mean=MEAN, std=STD),
        ToTensorV2(),
    ])


def get_val_transform(use_clahe: bool = True, size: int = IMAGE_SIZE) -> A.Compose:
    """Doğrulama / test / web: yalnızca CLAHE + normalize (rastgelelik yok)."""
    return A.Compose(_base(use_clahe, size) + [
        A.Normalize(mean=MEAN, std=STD),
        ToTensorV2(),
    ])


def get_inference_transform(use_clahe: bool = True) -> A.Compose:
    """Tek görüntü tahmini (web/CLI) için dönüşüm; eğitimdeki doğrulama akışıyla aynıdır."""
    return get_val_transform(use_clahe=use_clahe)


def to_model_input(image_rgb: np.ndarray, use_clahe: bool = True):
    """RGB uint8 numpy -> [1, 3, H, W] tensör."""
    return get_inference_transform(use_clahe)(image=image_rgb)["image"].unsqueeze(0)


def pil_to_tensor(pil_image: Image.Image, use_clahe: bool = True):
    """Web'den gelen PIL görüntüsünü model girişine çevirir: [1, 3, 224, 224]."""
    return to_model_input(np.array(pil_image.convert("RGB")), use_clahe=use_clahe)


def denormalize(tensor) -> np.ndarray:
    """[3, H, W] normalize tensör -> RGB uint8 (görselleştirme için)."""
    arr = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    arr = arr * np.array(STD) + np.array(MEAN)
    return np.clip(arr * 255.0, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    print("Preprocess modülü yüklendi ✓")
    print(f"  Hedef boyut : {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"  CLAHE       : clip={CLAHE_CLIP}, grid={CLAHE_GRID} (LAB-L kanalı)")
