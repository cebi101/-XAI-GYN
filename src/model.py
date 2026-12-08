"""
XAI-GYN | src/model.py
Transfer öğrenme ile Pap smear hücre sınıflandırıcısı (EfficientNet-B0 veya ResNet50).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from torchvision import models

SUPPORTED_MODELS = ("efficientnet", "resnet50")


def get_device(prefer: Optional[str] = None) -> str:
    """Kullanılabilir en hızlı cihaz: CUDA > Apple MPS > CPU."""
    if prefer:
        return prefer
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ─────────────────────────────────────
# Model Sınıfı
# ─────────────────────────────────────
class XAIGynModel(nn.Module):
    """
    ImageNet ile önceden eğitilmiş omurga + yeni sınıflandırma başlığı.

    Args:
        num_classes : Sınıf sayısı (2: benign / malign)
        dropout_rate: Başlıktaki dropout oranı
        pretrained  : ImageNet ağırlıkları indirilsin/kullanılsın mı
        model_type  : "efficientnet" (EfficientNet-B0) veya "resnet50"
    """

    def __init__(self, num_classes: int = 2, dropout_rate: float = 0.3,
                 pretrained: bool = True, model_type: str = "efficientnet"):
        super().__init__()
        model_type = model_type.lower()
        if model_type not in SUPPORTED_MODELS:
            raise ValueError(f"model_type {SUPPORTED_MODELS} içinden olmalı, verilen: {model_type!r}")
        self.num_classes = num_classes
        self.model_type = model_type

        if model_type == "resnet50":
            weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
            base = models.resnet50(weights=weights)
            self.features = nn.Sequential(
                base.conv1, base.bn1, base.relu, base.maxpool,
                base.layer1, base.layer2, base.layer3, base.layer4,
            )
            self.avgpool = base.avgpool
            in_features = base.fc.in_features
        else:
            weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            base = models.efficientnet_b0(weights=weights)
            self.features = base.features
            self.avgpool = base.avgpool
            in_features = base.classifier[1].in_features

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

    def get_gradcam_target_layers(self):
        """Grad-CAM için son evrişim bloğu."""
        if self.model_type == "resnet50":
            return [self.features[-1][-1]]   # layer4'ün son bloğu (7x7)
        return [self.features[-1]]           # EfficientNet son blok (7x7)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Softmax olasılıkları [N, num_classes]."""
        was_training = self.training
        self.eval()
        with torch.no_grad():
            probs = torch.softmax(self.forward(x), dim=1)
        if was_training:
            self.train()
        return probs


# ─────────────────────────────────────
# Kaydetme / Yükleme
# ─────────────────────────────────────
def save_checkpoint(model: XAIGynModel, path: str, epoch: int, val_acc: float,
                    optimizer_state=None, extra: Optional[Dict[str, Any]] = None,
                    half: bool = False) -> None:
    """
    Checkpoint kaydeder.

    Args:
        extra: ek bilgiler (ör. use_clahe, threshold, metrikler). Yüklemede aynen geri gelir.
        half : ağırlıkları float16 sakla (dosya boyutu yarıya iner; yüklemede float32'ye döner).
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    if half:
        state = {k: (v.half() if v.is_floating_point() else v) for k, v in state.items()}
    checkpoint = {
        "epoch": epoch,
        "val_acc": float(val_acc),
        "model_state": state,
        "num_classes": model.num_classes,
        "model_type": model.model_type,
        "extra": extra or {},
    }
    if optimizer_state:
        checkpoint["optimizer_state"] = optimizer_state
    torch.save(checkpoint, path)
    print(f"[Model] Checkpoint kaydedildi → {path} (epoch={epoch}, val_acc={val_acc:.4f})")


def load_checkpoint(path: str, device: str = "cpu", fallback_type: str = "efficientnet") -> XAIGynModel:
    """Kaydedilmiş checkpoint'ten modeli kurar. Ek bilgiler `model.meta` içinde döner."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = XAIGynModel(
        num_classes=checkpoint.get("num_classes", 2),
        pretrained=False,
        model_type=checkpoint.get("model_type") or fallback_type,
    )
    state = {k: (v.float() if v.is_floating_point() else v) for k, v in checkpoint["model_state"].items()}
    model.load_state_dict(state, strict=True)   # uyuşmayan ağırlık sessizce geçilmesin
    model.meta = {
        "epoch": checkpoint.get("epoch"),
        "val_acc": checkpoint.get("val_acc"),
        **checkpoint.get("extra", {}),
    }
    model.to(device).eval()
    print(f"[Model] Checkpoint yüklendi ← {path} ({model.model_type}, epoch={checkpoint.get('epoch', '?')})")
    return model


def get_model(device: str = "cpu", pretrained: bool = True, model_type: str = "efficientnet") -> XAIGynModel:
    """Yeni model oluşturur ve cihaza taşır."""
    model = XAIGynModel(pretrained=pretrained, model_type=model_type).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] XAIGynModel ({model_type}) — {n_params:,} eğitilebilir parametre")
    return model


if __name__ == "__main__":
    dev = get_device()
    m = get_model(device=dev, pretrained=False)
    print(m(torch.randn(2, 3, 224, 224, device=dev)).shape)
