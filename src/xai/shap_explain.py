"""
XAI-GYN | src/xai/shap_explain.py
SHAP (SHapley Additive exPlanations, Lundberg & Lee, 2017) — GradientExplainer.

Fikir: Her pikselin tahmine katkısı, bir "referans" görüntü kümesine (background)
göre hesaplanır. GradientExplainer, referans ile gerçek görüntü arasındaki yol
boyunca gradyanları örnekleyerek (beklenen gradyanlar) Shapley değerlerine yaklaşır.
Referans olarak gerçek hücre görüntüleri kullanmak, siyah/boş görüntüden daha anlamlıdır.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))


def load_background(n: int = 8, seed: int = 0, use_clahe: bool = True):
    """Eğitim bölmesinden n görüntülük SHAP referans kümesi (yoksa None)."""
    try:
        import torch
        from src.dataset import DEFAULT_IMAGE_DIR, load_splits
        from src.preprocess import get_inference_transform
        df = load_splits(create_if_missing=False)
        import pandas as pd
        tv = df[df.split == "trainval"]
        pick = pd.concat([tv[tv.label == lab].sample(min((tv.label == lab).sum(), n // 2), random_state=seed)
                          for lab in ("benign", "malign")])
        tf = get_inference_transform(use_clahe)
        ims = [np.array(Image.open(DEFAULT_IMAGE_DIR / f).convert("RGB")) for f in pick["file"]]
        return torch.stack([tf(image=im)["image"] for im in ims])
    except Exception:
        return None


def shap_explain(model, pil_image: Image.Image, background_images=None, n_evals: int = 50,
                 class_idx: Optional[int] = None, seed: int = 42) -> dict:
    """
    Returns:
        importance_map: [224, 224] 0..1 (hedef sınıf lehine pozitif katkı, hafif yumuşatılmış)
        overlay_image : RGB bindirme
        shap_values   : ham değerler [3, 224, 224]
        pred_class_idx, summary
        Hata olursa {"error": "..."}
    """
    try:
        import shap
    except ImportError:
        return {"error": "shap kütüphanesi yüklü değil (pip install shap)"}

    try:
        import cv2
        import torch
        from src.preprocess import IMAGE_SIZE, pil_to_tensor
        from src.xai.gradcam import model_meta

        device = next(model.parameters()).device
        model.eval()
        use_clahe = model_meta(model)["use_clahe"]
        x = pil_to_tensor(pil_image, use_clahe=use_clahe).to(device)
        if background_images is None:
            background_images = load_background(use_clahe=use_clahe)
        if background_images is None:
            background_images = torch.zeros(4, 3, IMAGE_SIZE, IMAGE_SIZE)
        bg = background_images.to(device)

        with torch.no_grad():
            pred = int(torch.softmax(model(x), 1).argmax(1).item())
        target = pred if class_idx is None else int(class_idx)

        torch.manual_seed(seed)
        np.random.seed(seed)
        explainer = shap.GradientExplainer(model, bg)
        sv = explainer.shap_values(x, nsamples=n_evals)
        # Sürüme göre biçim: liste [sınıf][1,3,H,W] ya da dizi [1,3,H,W,sınıf]
        if isinstance(sv, list):
            vals = np.asarray(sv[target])[0]
        else:
            sv = np.asarray(sv)
            vals = sv[0, ..., target] if sv.ndim == 5 else sv[0]
        signed = vals.sum(axis=0)                      # kanallar toplamı [H, W]
        pos = np.maximum(signed, 0)
        pos = cv2.GaussianBlur(pos.astype(np.float32), (0, 0), sigmaX=3)
        imp = pos / pos.max() if pos.max() > 0 else pos

        img_np = np.array(pil_image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE)))
        colored = cv2.cvtColor(cv2.applyColorMap((imp * 255).astype(np.uint8), cv2.COLORMAP_PLASMA),
                               cv2.COLOR_BGR2RGB)
        overlay = np.clip(0.6 * img_np + 0.4 * colored, 0, 255).astype(np.uint8)
        return {
            "shap_values": vals,
            "importance_map": imp.astype(np.float32),
            "overlay_image": overlay,
            "pred_class_idx": target,
            "summary": f"SHAP: hedef sınıf {target}, pozitif katkıların toplamı {float(np.maximum(signed, 0).sum()):.3f}",
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"error": str(e)}


if __name__ == "__main__":
    print("SHAP modülü yüklendi ✓")
