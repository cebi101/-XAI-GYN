"""
XAI-GYN | src/xai/lime_explain.py
LIME (Local Interpretable Model-agnostic Explanations, Ribeiro ve ark., 2016).

Fikir: Görüntü süperpiksellere (benzer renkli küçük bölgelere) ayrılır. Rastgele
süperpiksel grupları gizlenerek yüzlerce sahte görüntü üretilir ve model bunlarla
çalıştırılır. Hangi bölge gizlenince olasılık en çok düşüyorsa, karar için o bölge
en önemlidir. Bu ilişki basit bir doğrusal modelle yaklaşık olarak hesaplanır.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))


def lime_explain(model, pil_image: Image.Image, class_names: list = None, num_samples: int = 500,
                 num_features: int = 8, n_segments: int = 60, class_idx: Optional[int] = None,
                 seed: int = 42) -> dict:
    """
    Returns:
        image_with_mask: en önemli süperpiksellerin sınırları çizilmiş görüntü (224x224 RGB)
        heatmap        : [224, 224] 0..1, süperpiksel ağırlıklarından (yalnız pozitif katkılar)
        pred_class_idx, pred_class_name, segments, weights
        Hata olursa {"error": "..."}
    """
    try:
        from lime import lime_image
        from skimage.segmentation import mark_boundaries, slic
    except ImportError:
        return {"error": "lime / scikit-image yüklü değil (pip install lime scikit-image)"}

    try:
        import torch
        from src.preprocess import IMAGE_SIZE, get_inference_transform
        from src.xai.gradcam import model_meta

        class_names = class_names or ["Benign", "Malign"]
        device = next(model.parameters()).device
        tf = get_inference_transform(model_meta(model)["use_clahe"])
        img = np.array(pil_image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR))

        def predict_fn(images_np):
            model.eval()
            out = []
            with torch.no_grad():
                for i in range(0, len(images_np), 64):
                    batch = torch.stack([tf(image=im.astype(np.uint8))["image"] for im in images_np[i:i + 64]])
                    out.append(torch.softmax(model(batch.to(device)), 1).float().cpu().numpy())
            return np.concatenate(out)

        def segmenter(im):
            return slic(im, n_segments=n_segments, compactness=10, sigma=1, start_label=0)

        explainer = lime_image.LimeImageExplainer(random_state=seed)
        exp = explainer.explain_instance(img, predict_fn, top_labels=2, hide_color=None,
                                         num_samples=num_samples, batch_size=64,
                                         segmentation_fn=segmenter, random_seed=seed)
        target = int(exp.top_labels[0]) if class_idx is None else int(class_idx)
        temp, mask = exp.get_image_and_mask(target, positive_only=True, num_features=num_features,
                                            hide_rest=False)
        boundaries = (mark_boundaries(temp / 255.0, mask, color=(1, 1, 0)) * 255).astype(np.uint8)

        weights = dict(exp.local_exp[target])
        heat = np.zeros(exp.segments.shape, np.float32)
        for seg_id, w in weights.items():
            heat[exp.segments == seg_id] = max(w, 0.0)
        if heat.max() > 0:
            heat /= heat.max()
        return {
            "image_with_mask": boundaries,
            "heatmap": heat,
            "pred_class_idx": target,
            "pred_class_name": class_names[target],
            "segments": exp.segments,
            "weights": weights,
        }
    except Exception as e:   # web arayüzü çökmesin; hata metni kullanıcıya gösterilir
        import traceback
        traceback.print_exc()
        return {"error": str(e)}


if __name__ == "__main__":
    print("LIME modülü yüklendi ✓")
