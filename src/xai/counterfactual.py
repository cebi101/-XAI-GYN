"""
XAI-GYN | src/xai/counterfactual.py
Karşı-olgusal (counterfactual) analiz: "Görüntü biraz farklı olsaydı karar değişir miydi?"

Görüntüye kademeli olarak bulanıklık, parlaklık ve kontrast değişikliği uygulanır;
her kademede model yeniden çalıştırılır. Kararın (benign <-> malign) değiştiği en küçük
değişiklik bulunur. Bu, modelin hangi görüntü koşullarına duyarlı olduğunu gösterir.

Şiddet ölçeği (0 = değişiklik yok, 1 = en güçlü değişiklik):
    bulanıklık      : Gauss sigma = şiddet x görüntünün kısa kenarının %5'i
    parlaklık (+/-) : her piksele +/- şiddet x 100 gri seviye
    kontrast (-)    : ortalamaya doğru sıkıştırma, şiddet 1 -> kontrastın %90'ı gider
    kontrast (+)    : ortalamadan uzaklaştırma, şiddet 1 -> kontrast 2 katı
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np
import torch
from PIL import Image

LEVELS = np.round(np.linspace(0.0, 1.0, 11), 2)


def _blur(img: np.ndarray, s: float) -> np.ndarray:
    if s <= 0:
        return img.copy()
    sigma = max(0.05 * min(img.shape[:2]) * s, 0.3)
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)


def _brightness(sign: int):
    def f(img: np.ndarray, s: float) -> np.ndarray:
        return np.clip(img.astype(np.float32) + sign * 100.0 * s, 0, 255).astype(np.uint8)
    return f


def _contrast(direction: int):
    def f(img: np.ndarray, s: float) -> np.ndarray:
        alpha = (1.0 - 0.9 * s) if direction < 0 else (1.0 + 1.0 * s)
        x = img.astype(np.float32)
        mean = x.mean(axis=(0, 1), keepdims=True)
        return np.clip(mean + alpha * (x - mean), 0, 255).astype(np.uint8)
    return f


@dataclass(frozen=True)
class Perturbation:
    key: str
    name_tr: str
    fn: Callable[[np.ndarray, float], np.ndarray]


PERTURBATIONS: List[Perturbation] = [
    Perturbation("bulaniklik", "bulanıklık artışı", _blur),
    Perturbation("parlaklik_artis", "parlaklık artışı", _brightness(+1)),
    Perturbation("parlaklik_azalis", "parlaklık azalışı", _brightness(-1)),
    Perturbation("kontrast_azalis", "kontrast azalışı", _contrast(-1)),
    Perturbation("kontrast_artis", "kontrast artışı", _contrast(+1)),
]


def simulate_image_change(image_np: np.ndarray, modification_type: str, intensity: float = 0.1) -> np.ndarray:
    """Tek bir değişikliği uygular (eski API: 'blur' | 'brightness' | 'contrast' de kabul edilir)."""
    alias = {"blur": "bulaniklik", "brightness": "parlaklik_artis", "contrast": "kontrast_azalis"}
    key = alias.get(modification_type, modification_type)
    for p in PERTURBATIONS:
        if p.key == key:
            return p.fn(image_np, float(intensity))
    raise ValueError(f"Bilinmeyen değişiklik türü: {modification_type}")


@torch.no_grad()
def _malign_probs(model, images: List[np.ndarray], use_clahe: bool, device) -> np.ndarray:
    from src.preprocess import get_inference_transform
    tf = get_inference_transform(use_clahe)
    out = []
    for i in range(0, len(images), 64):
        batch = torch.stack([tf(image=im)["image"] for im in images[i:i + 64]]).to(device)
        out.append(torch.softmax(model(batch), 1)[:, 1].float().cpu().numpy())
    return np.concatenate(out)


def counterfactual_analysis(model, image, threshold: Optional[float] = None,
                            device=None, levels: np.ndarray = LEVELS) -> Dict:
    """
    Args:
        image: PIL.Image veya RGB uint8 numpy
    Returns (JSON'a yazılabilir, 'cf_image' hariç):
        {
          "baslangic": {"malign_olasiligi", "sinif"},
          "esik": float,
          "egriler": {anahtar: {"ad", "seviyeler": [...], "malign_olasiligi": [...],
                                "karar_degisim_seviyesi": float | None}},
          "dayaniklilik": karar değişmeyen değişiklik türlerinin oranı (0..1),
          "en_kucuk_degisim": {"anahtar", "ad", "seviye", "yeni_olasilik"} | None,
          "metin": sade Türkçe özet,
          "cf_image": kararı değiştiren en küçük değişikliğin görüntüsü (numpy) | None
        }
    """
    from src.xai.gradcam import model_meta

    rgb = np.array(image.convert("RGB")) if isinstance(image, Image.Image) else np.asarray(image)
    meta = model_meta(model)
    thr = meta["threshold"] if threshold is None else float(threshold)
    device = device or next(model.parameters()).device
    model.eval()

    images, index = [], []
    for p in PERTURBATIONS:
        for lv in levels:
            images.append(p.fn(rgb, float(lv)))
            index.append((p.key, float(lv)))
    probs = _malign_probs(model, images, meta["use_clahe"], device)

    p0 = float(probs[0])   # her eğrinin ilk seviyesi (0) değişikliksiz görüntüdür
    c0 = int(p0 >= thr)
    curves, best = {}, None
    for p in PERTURBATIONS:
        sel = [i for i, (k, _) in enumerate(index) if k == p.key]
        ps = probs[sel]
        flip = None
        for i, lv in zip(sel, levels):
            if int(probs[i] >= thr) != c0:
                flip = float(lv)
                if best is None or flip < best["seviye"]:
                    best = {"anahtar": p.key, "ad": p.name_tr, "seviye": flip,
                            "yeni_olasilik": float(probs[i]), "_img": images[i]}
                break
        curves[p.key] = {"ad": p.name_tr, "seviyeler": [float(x) for x in levels],
                         "malign_olasiligi": [float(x) for x in ps], "karar_degisim_seviyesi": flip}

    n_stable = sum(1 for c in curves.values() if c["karar_degisim_seviyesi"] is None)
    result = {
        "baslangic": {"malign_olasiligi": p0, "sinif": "Malign" if c0 else "Benign"},
        "esik": thr,
        "egriler": curves,
        "dayaniklilik": n_stable / len(curves),
        "en_kucuk_degisim": None,
        "cf_image": None,
    }
    if best is not None:
        result["cf_image"] = best.pop("_img")
        result["en_kucuk_degisim"] = best
    result["metin"] = _summary_text(result)
    return result


def _summary_text(r: Dict) -> str:
    cls = r["baslangic"]["sinif"]
    other = "Benign" if cls == "Malign" else "Malign"
    p0 = r["baslangic"]["malign_olasiligi"]
    lines = [f"💡 Karşı-olgusal analiz (5 değişiklik türü x 11 kademe, eşik %{r['esik'] * 100:.0f}):"]
    flipped = [(c["karar_degisim_seviyesi"], c["ad"], k) for k, c in r["egriler"].items()
               if c["karar_degisim_seviyesi"] is not None]
    if not flipped:
        lines.append(f"Hiçbir bulanıklık, parlaklık veya kontrast değişikliğinde karar {cls} olarak kaldı; "
                     f"model bu görüntü koşullarına karşı dayanıklı.")
    else:
        for lv, ad, k in sorted(flipped):
            pn = r["egriler"][k]["malign_olasiligi"][int(round(lv * 10))]
            lines.append(f"• {ad.capitalize()} %{lv * 100:.0f} şiddete ulaşınca karar {cls} → {other} "
                         f"(malign olasılığı %{p0 * 100:.0f} → %{pn * 100:.0f}).")
        stable = [c["ad"] for c in r["egriler"].values() if c["karar_degisim_seviyesi"] is None]
        if stable:
            lines.append("• Kararı değiştirmeyenler: " + ", ".join(stable) + ".")
        if min(f[0] for f in flipped) <= 0.2:
            lines.append("⚠️ Küçük bir görüntü değişikliği kararı çevirebiliyor: bu görüntüde model kararsız, "
                         "uzman incelemesi özellikle önemli.")
    return "\n".join(lines)


def plot_counterfactual_curves(result: Dict, save_path: Optional[str] = None):
    """Her değişiklik türü için malign olasılığı – şiddet eğrisi. save_path yoksa PNG bytes döner."""
    import io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for c in result["egriler"].values():
        ax.plot(np.array(c["seviyeler"]) * 100, np.array(c["malign_olasiligi"]) * 100, marker="o", ms=3,
                label=c["ad"])
    ax.axhline(result["esik"] * 100, color="gray", ls="--", lw=1, label="karar eşiği")
    ax.set(xlabel="Değişiklik şiddeti (%)", ylabel="Malign olasılığı (%)", ylim=(-2, 102),
           title="Karşı-olgusal analiz")
    ax.legend(fontsize=7, loc="best")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=140, bbox_inches="tight")
        plt.close(fig)
        return None
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def generate_counterfactual_explanation(model, original_pil_img, current_prob=None, current_class=None,
                                        device="cpu") -> str:
    """Eski API ile uyumlu: yalnızca özet metni döndürür."""
    return counterfactual_analysis(model, original_pil_img, device=device)["metin"]
