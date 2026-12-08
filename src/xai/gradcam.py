"""
XAI-GYN | src/xai/gradcam.py
Grad-CAM ısı haritası (Selvaraju ve ark., 2017).

Fikir: Son evrişim katmanının çıktısı (aktivasyonlar) ile hedef sınıf skorunun bu
çıktıya göre türevleri (gradyanlar) birleştirilir. Kanal başına ortalama gradyan,
o kanalın "önem ağırlığı"dır; ağırlıklı toplam + ReLU = ısı haritası.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))


def model_meta(model) -> dict:
    """Checkpoint'ten gelen ön işleme / eşik bilgisi (yoksa varsayılanlar)."""
    meta = getattr(model, "meta", None) or {}
    return {"use_clahe": meta.get("use_clahe", True), "threshold": float(meta.get("threshold", 0.5))}


# ─────────────────────────────────────
# Grad-CAM
# ─────────────────────────────────────
class GradCAM:
    """
    Kullanım:
        with GradCAM(model, model.get_gradcam_target_layers()[0]) as cam:
            heatmap = cam.generate(input_tensor, class_idx=1)   # [h, w], 0..1

    Kancalar (hook) `remove()` ya da `with` bloğu bitince kaldırılır; böylece aynı
    model üzerinde tekrar tekrar çağrıldığında kanca birikmez.
    """

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self._handle = target_layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, inputs, output):
        self.activations = output.detach()
        if output.requires_grad:
            output.register_hook(self._save_grad)   # tensör kancası: inplace işlemlerle güvenli

    def _save_grad(self, grad):
        self.gradients = grad.detach()

    def remove(self):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()

    def __del__(self):
        try:
            self.remove()
        except Exception:
            pass

    def generate(self, input_tensor: torch.Tensor, class_idx: Optional[int] = None) -> np.ndarray:
        """
        Args:
            input_tensor: [1, 3, H, W] model girişi
            class_idx   : hedef sınıf (None -> en olası sınıf)
        Returns:
            [h, w] float32 ısı haritası, 0..1 aralığında (EfficientNet/ResNet için 7x7)
        """
        self.model.eval()
        device = next(self.model.parameters()).device
        x = input_tensor.to(device)
        with torch.enable_grad():
            out = self.model(x)
            if class_idx is None:
                class_idx = int(out.argmax(dim=1).item())
            self.model.zero_grad(set_to_none=True)
            out[0, class_idx].backward()

        weights = self.gradients[0].mean(dim=(1, 2))                       # [C]
        cam = F.relu((weights[:, None, None] * self.activations[0]).sum(0))
        cam = cam.float().cpu().numpy()
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam)
        return cam.astype(np.float32)

    # ── görselleştirme yardımcıları ──
    @staticmethod
    def resize_heatmap(heatmap: np.ndarray, target_size: tuple) -> np.ndarray:
        h, w = target_size
        return cv2.resize(heatmap.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)

    @staticmethod
    def overlay_on_image(original_image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4,
                         colormap: int = cv2.COLORMAP_JET) -> np.ndarray:
        """Isı haritasını RGB görüntünün üzerine bindirir. Çıktı: RGB uint8."""
        h, w = original_image.shape[:2]
        hm = GradCAM.resize_heatmap(heatmap, (h, w))
        colored = cv2.cvtColor(cv2.applyColorMap((hm * 255).astype(np.uint8), colormap), cv2.COLOR_BGR2RGB)
        return np.clip((1 - alpha) * original_image + alpha * colored, 0, 255).astype(np.uint8)

    @staticmethod
    def save_comparison(original: np.ndarray, overlay: np.ndarray, heatmap: np.ndarray,
                        save_path: str, title: str = ""):
        """Orijinal | Isı haritası | Bindirme karşılaştırma görseli."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        hm = GradCAM.resize_heatmap(heatmap, original.shape[:2])
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        for ax, img, t in zip(axes, (original, hm, overlay), ("Orijinal", "Grad-CAM", "Bindirme")):
            im = ax.imshow(img, cmap="jet" if img.ndim == 2 else None)
            ax.set_title(t)
            ax.axis("off")
        if title:
            fig.suptitle(title)
        plt.tight_layout()
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)


def gradcam_map(model, input_tensor: torch.Tensor, class_idx: Optional[int] = None) -> np.ndarray:
    """Tek seferlik Grad-CAM (kancayı ekler, haritayı üretir, kancayı kaldırır)."""
    with GradCAM(model, model.get_gradcam_target_layers()[0]) as cam:
        return cam.generate(input_tensor, class_idx)


def heatmap_location_text(heatmap: np.ndarray, top_fraction: float = 0.2) -> str:
    """Isı haritasının en yoğun bölgesinin görüntüdeki konumunu sade dille söyler."""
    hm = GradCAM.resize_heatmap(heatmap, (100, 100))
    thr = np.quantile(hm, 1 - top_fraction)
    ys, xs = np.nonzero(hm >= thr)
    if len(xs) == 0:
        return "belirgin bir odak yok"
    cy, cx = ys.mean() / 100, xs.mean() / 100
    if abs(cx - 0.5) < 0.17 and abs(cy - 0.5) < 0.17:
        return "görüntünün merkezinde"
    v = "üst" if cy < 0.4 else ("alt" if cy > 0.6 else "")
    h = "sol" if cx < 0.4 else ("sağ" if cx > 0.6 else "")
    return f"görüntünün {(v + ' ' + h).strip() or 'orta'} kısmında"


# ─────────────────────────────────────
# Tek görüntü analizi
# ─────────────────────────────────────
def analyze_image(model, image_input, class_names: list = None, save_path: str = None,
                  threshold: Optional[float] = None) -> dict:
    """
    Tek görüntü için tahmin + Grad-CAM.

    Returns: class_idx, class_name, confidence, probabilities [benign, malign],
             heatmap (7x7, 0..1), overlay (orijinal boyutta RGB), original, explanation, threshold
    """
    from src.preprocess import pil_to_tensor

    class_names = class_names or ["Benign", "Malign"]
    if isinstance(image_input, (str, Path)):
        pil_img = Image.open(image_input).convert("RGB")
    elif isinstance(image_input, Image.Image):
        pil_img = image_input.convert("RGB")
    else:
        raise TypeError("image_input PIL.Image veya dosya yolu olmalı")

    meta = model_meta(model)
    thr = meta["threshold"] if threshold is None else float(threshold)
    original = np.array(pil_img)
    device = next(model.parameters()).device
    x = pil_to_tensor(pil_img, use_clahe=meta["use_clahe"]).to(device)

    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].float().cpu().numpy()
    malign_prob = float(probs[1])
    class_idx = 1 if malign_prob >= thr else 0
    confidence = float(probs[class_idx])

    heatmap = gradcam_map(model, x, class_idx)
    overlay = GradCAM.overlay_on_image(original, heatmap, alpha=0.45)
    explanation = _generate_explanation(class_idx, confidence, malign_prob, class_names, heatmap, thr)

    if save_path:
        GradCAM.save_comparison(original, overlay, heatmap, save_path,
                                f"Tahmin: {class_names[class_idx]} (%{confidence * 100:.1f})")
    return {
        "class_idx": class_idx,
        "class_name": class_names[class_idx],
        "confidence": confidence,
        "probabilities": [float(probs[0]), float(probs[1])],
        "heatmap": heatmap,
        "overlay": overlay,
        "original": original,
        "explanation": explanation,
        "threshold": thr,
    }


def _generate_explanation(class_idx: int, confidence: float, malign_prob: float, class_names: list,
                          heatmap: Optional[np.ndarray] = None, threshold: float = 0.5) -> str:
    """
    Yalnızca ölçülen değerlere dayanan açıklama metni.
    (Önceki sürümdeki sabit "%15 daha az belirgin olsaydı" cümlesi hesaplanmadığı için kaldırıldı;
    gerçek karşı-olgusal analiz src/xai/counterfactual.py içindedir.)
    """
    icon = "🔴" if class_idx == 1 else "🟢"
    lines = [
        f"{icon} Tahmin: {class_names[class_idx]} (güven %{confidence * 100:.1f})",
        f"Malign olasılığı %{malign_prob * 100:.1f}; karar eşiği %{threshold * 100:.0f}.",
    ]
    if heatmap is not None:
        lines.append(f"Grad-CAM: modelin bu karar için en çok dikkat ettiği bölge {heatmap_location_text(heatmap)}.")
    lines.append("Not: Isı haritası modelin nereye baktığını gösterir; tıbbi bir nedensellik kanıtı değildir.")
    return "\n".join(lines)


if __name__ == "__main__":
    print("GradCAM modülü yüklendi ✓")
