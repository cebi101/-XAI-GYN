"""
XAI-GYN | run_train.py
Tüm eğitim hattını sırayla çalıştırır:
  1) EfficientNet-B0 ve ResNet50: 5 katlı çapraz doğrulama + ayrı test seti
  2) U-Net segmentasyonu (otomatik maskelerle)
  3) XAI karşılaştırması (Grad-CAM / LIME / SHAP) ve karşı-olgusal analiz

Apple Silicon (MPS) üzerinde toplam ~3-4 saat sürer. Tek tek çalıştırmak için:
  python -m src.train --model efficientnet
  python -m src.segmentation
  python -m src.xai.karsilastirma --model efficientnet
"""

from src import segmentation, train
from src.xai import karsilastirma

if __name__ == "__main__":
    cfg = dict(train.DEFAULT_CONFIG)
    for model_type in ("efficientnet", "resnet50"):
        train.cross_validate(model_type, cfg)
        train.train_final(model_type, cfg)
    segmentation.train_unet()
    karsilastirma.run("efficientnet")
