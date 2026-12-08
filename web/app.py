"""
XAI-GYN | web/app.py
Flask REST API: Pap smear hücre görüntüsü al → sınıflandır → açıkla.

Uç noktalar:
    GET  /             Web arayüzü
    GET  /health       Sunucu ve model durumu
    GET  /model_info   Eğitim/test metrikleri (sonuclar/ klasöründen)
    POST /predict      Görüntü analizi (form-data: image, xai_method, model_type)
    POST /generate_pdf PDF rapor (JSON: /predict yanıtı)

Çalıştırma:
    python web/app.py                    # http://localhost:5050
    gunicorn -b 0.0.0.0:5000 --chdir web app:app
"""

from __future__ import annotations

import base64
import io
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Dict, Optional

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
import numpy as np
import torch
from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.model import SUPPORTED_MODELS, get_device  # noqa: E402

CHECKPOINT_DIR = ROOT / "models" / "checkpoints"
RESULTS_DIR = ROOT / "sonuclar"
SUPPORTED_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "tif", "tiff"}
VALID_XAI_METHODS = ("gradcam", "lime", "shap")
MIN_IMAGE_SIDE = 8
# Veri setindeki en büyük görüntü 517 px. Daha büyük yüklemeler bu boyuta küçültülür;
# karşı-olgusal analiz görüntünün 55 kopyasını ürettiği için büyük fotoğraflar belleği taşırabilir.
MAX_IMAGE_SIDE = 1024
DISPLAY_SIZE = 400
CLASS_NAMES = ["Benign", "Malign"]
# Web'de yanıt süresi için daha az örnek (karşılaştırma betiği 500 / 50 kullanır)
WEB_LIME_SAMPLES = int(os.environ.get("XAI_GYN_LIME_SAMPLES", 300))
WEB_SHAP_SAMPLES = int(os.environ.get("XAI_GYN_SHAP_SAMPLES", 30))

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024   # 32 MB
app.json.ensure_ascii = False


# ─────────────────────────────────────
# Model servisi
# ─────────────────────────────────────
class ModelService:
    """
    Modelleri ilk ihtiyaçta bir kez yükler ve paylaşır.

    Grad-CAM modele geçici kanca taktığı için aynı modelde eşzamanlı iki analiz
    birbirini bozabilir; bu yüzden analizler bir kilitle sırayla çalıştırılır.
    """

    def __init__(self, checkpoint_dir: Path = CHECKPOINT_DIR, device: Optional[str] = None):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.device = device or os.environ.get("XAI_GYN_DEVICE") or get_device()
        self._models: Dict[str, torch.nn.Module] = {}
        self._unet = None
        self._unet_checked = False
        self._background = None
        self.lock = threading.Lock()

    def checkpoint_path(self, model_type: str) -> Path:
        return self.checkpoint_dir / f"{model_type}_best.pth"

    def available(self, model_type: str) -> bool:
        return self.checkpoint_path(model_type).exists()

    def classifier(self, model_type: str):
        """Eğitilmiş sınıflandırıcıyı döndürür; checkpoint yoksa açıkça işaretlenmiş demo model."""
        if model_type not in self._models:
            from src.model import XAIGynModel, load_checkpoint
            path = self.checkpoint_path(model_type)
            if path.exists():
                model = load_checkpoint(str(path), device=self.device)
                model.is_demo = False
            else:
                print(f"[App] UYARI: {path} yok — DEMO model (rastgele ağırlık, sonuçlar anlamsız)")
                model = XAIGynModel(pretrained=False, model_type=model_type).to(self.device).eval()
                model.meta = {"use_clahe": True, "threshold": 0.5}
                model.is_demo = True
            self._models[model_type] = model
        return self._models[model_type]

    def unet(self):
        """Eğitilmiş U-Net (yoksa None — sahte segmentasyon çizilmez)."""
        if not self._unet_checked:
            self._unet_checked = True
            path = self.checkpoint_dir / "unet_best.pth"
            if path.exists():
                from src.models.unet import get_unet_model
                self._unet = get_unet_model(device=self.device, pretrained_path=str(path))
        return self._unet

    def shap_background(self, use_clahe: bool):
        if self._background is None:
            from src.xai.shap_explain import load_background
            self._background = load_background(use_clahe=use_clahe)
        return self._background


service = ModelService()


# ─────────────────────────────────────
# Yardımcılar
# ─────────────────────────────────────
def to_b64_png(arr_or_pil) -> str:
    pil = arr_or_pil if isinstance(arr_or_pil, Image.Image) else Image.fromarray(np.asarray(arr_or_pil).astype(np.uint8))
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def display_resize(rgb: np.ndarray, size: int = DISPLAY_SIZE) -> np.ndarray:
    """Uzun kenarı `size` olacak şekilde, en-boy oranını koruyarak büyütür/küçültür."""
    h, w = rgb.shape[:2]
    s = size / max(h, w)
    interp = cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA
    return cv2.resize(rgb, (max(1, round(w * s)), max(1, round(h * s))), interpolation=interp)


def colorize(heat: np.ndarray, shape) -> np.ndarray:
    h, w = shape[:2]
    hm = cv2.resize(heat.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(cv2.applyColorMap((np.clip(hm, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET),
                        cv2.COLOR_BGR2RGB)


def load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def bad_request(msg: str, code: int = 400):
    return jsonify({"error": msg}), code


# ─────────────────────────────────────
# Uç noktalar
# ─────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    models = {m: service.available(m) for m in SUPPORTED_MODELS}
    return jsonify({
        "status": "ok",
        "model_status": "checkpoint" if any(models.values()) else "demo",
        "models": models,
        "unet": (CHECKPOINT_DIR / "unet_best.pth").exists(),
        "device": service.device,
        "timestamp": time.time(),
    })


@app.route("/model_info")
def model_info():
    info = {}
    for m in SUPPORTED_MODELS:
        cv = load_json(RESULTS_DIR / "capraz_dogrulama" / f"{m}_cv_ozet.json")
        te = load_json(RESULTS_DIR / "test" / f"{m}_test_sonuclari.json")
        info[m] = {
            "cv_mean": cv and cv.get("mean"),
            "cv_std": cv and cv.get("std"),
            "test": te and {k: te["esik_0.5"][k] for k in
                            ("accuracy", "auc_roc", "f1_malign", "sensitivity", "specificity")},
            "test_ci95": te and te.get("ci95_esik_0.5"),
            "n_test": te and te.get("n_test"),
        }
    info["unet"] = load_json(RESULTS_DIR / "segmentasyon" / "unet_sonuclari.json")
    return jsonify(info)


@app.route("/predict", methods=["POST"])
def predict():
    t0 = time.time()

    # ── Girdi kontrolleri ──
    file = request.files.get("image")
    if file is None:
        return bad_request("Görüntü dosyası bulunamadı ('image' alanı gerekli).")
    if not file.filename:
        return bad_request("Dosya adı boş.")
    ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in SUPPORTED_EXTENSIONS:
        return bad_request(f"Desteklenmeyen dosya türü: .{ext or '?'} (JPG, PNG, BMP, TIFF)")
    xai_method = request.form.get("xai_method", "gradcam").lower()
    if xai_method not in VALID_XAI_METHODS:
        xai_method = "gradcam"
    model_type = request.form.get("model_type", "efficientnet").lower()
    if model_type not in SUPPORTED_MODELS:
        model_type = "efficientnet"
    try:
        pil_img = Image.open(io.BytesIO(file.read())).convert("RGB")
    except (UnidentifiedImageError, OSError):
        return bad_request("Dosya okunamadı: geçerli bir görüntü değil.")
    if min(pil_img.size) < MIN_IMAGE_SIDE:
        return bad_request(f"Görüntü çok küçük ({pil_img.size[0]}x{pil_img.size[1]} px).")
    if max(pil_img.size) > MAX_IMAGE_SIDE:
        pil_img.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.LANCZOS)

    try:
        with service.lock:
            result = analyze(pil_img, xai_method, model_type)
    except Exception as e:   # beklenmeyen hata: ayrıntı sunucu kaydında
        import traceback
        traceback.print_exc()
        return bad_request(f"Analiz sırasında hata: {e}", 500)
    result["processing_ms"] = int((time.time() - t0) * 1000)
    return jsonify(result)


def analyze(pil_img: Image.Image, xai_method: str, model_type: str) -> Dict:
    from src.segmentation import draw_contours, segment
    from src.xai.counterfactual import counterfactual_analysis, plot_counterfactual_curves
    from src.xai.gradcam import GradCAM, analyze_image

    model = service.classifier(model_type)
    rgb = np.array(pil_img)
    shown = display_resize(rgb)

    # 1) Sınıflandırma + Grad-CAM
    g = analyze_image(model, pil_img, class_names=CLASS_NAMES)
    malign_prob = g["probabilities"][1]
    explanation = [g["explanation"]]

    # 2) Segmentasyon (U-Net) + N/C oranı + Grad-CAM'in çekirdek odağı
    seg_b64, seg_info = None, None
    unet = service.unet()
    if unet is not None:
        s = segment(unet, rgb, service.device)
        seg_b64 = to_b64_png(display_resize(draw_contours(rgb, s, thickness=max(1, min(rgb.shape[:2]) // 60))))
        hm = GradCAM.resize_heatmap(g["heatmap"], rgb.shape[:2])
        top = hm >= np.quantile(hm, 0.8)
        focus = float((top & s["nucleus"]).sum() / max(top.sum(), 1))
        seg_info = {"nc_ratio": round(s["nc_ratio"], 3),
                    "nucleus_fraction": round(float(s["nucleus"].mean()), 3),
                    "gradcam_nucleus_focus": round(focus, 3)}
        explanation.append(
            f"🔬 U-Net: çekirdek/hücre alan oranı (N/C) ≈ {s['nc_ratio']:.2f}. "
            f"Grad-CAM'in en yoğun %20'lik bölgesinin %{focus * 100:.0f}'i çekirdek üzerinde "
            f"(çekirdek görüntünün %{s['nucleus'].mean() * 100:.0f}'ini kaplıyor).")
    else:
        explanation.append("🔬 Segmentasyon modeli (models/checkpoints/unet_best.pth) bulunamadı; "
                           "hücre sınırı çizilmedi.")

    # 3) Seçilen XAI yöntemi
    xai_label = "Grad-CAM"
    overlay = g["overlay"]
    if xai_method == "lime":
        from src.xai.lime_explain import lime_explain
        r = lime_explain(model, pil_img, class_names=CLASS_NAMES, class_idx=g["class_idx"], num_samples=WEB_LIME_SAMPLES)
        if "error" in r:
            xai_label = f"Grad-CAM (LIME çalışmadı: {r['error']})"
        else:
            overlay, xai_label = r["image_with_mask"], "LIME"
    elif xai_method == "shap":
        from src.xai.shap_explain import shap_explain
        r = shap_explain(model, pil_img, service.shap_background(model.meta.get("use_clahe", True)),
                         class_idx=g["class_idx"], n_evals=WEB_SHAP_SAMPLES)
        if "error" in r:
            xai_label = f"Grad-CAM (SHAP çalışmadı: {r['error']})"
        else:
            overlay, xai_label = r["overlay_image"], "SHAP"

    # 4) Karşı-olgusal analiz
    cf = counterfactual_analysis(model, rgb, device=service.device)
    explanation.append(cf["metin"])
    cf_public = {k: v for k, v in cf.items() if k != "cf_image"}

    meta = getattr(model, "meta", {}) or {}
    return {
        "class_name": g["class_name"],
        "class_idx": g["class_idx"],
        "confidence": round(g["confidence"] * 100, 2),
        "probabilities": {"benign": round(g["probabilities"][0] * 100, 2),
                          "malign": round(malign_prob * 100, 2)},
        "threshold": g["threshold"],
        "lezyon_detected": g["class_idx"] == 1,   # anormal (displazi/karsinom) hücre şüphesi
        "explanation": "\n\n".join(explanation),
        "original_b64": to_b64_png(shown),
        "heatmap_b64": to_b64_png(colorize(g["heatmap"], shown.shape)),
        "overlay_b64": to_b64_png(display_resize(overlay)),
        "segmentation_b64": seg_b64,
        "segmentation": seg_info,
        "counterfactual": cf_public,
        "counterfactual_plot_b64": base64.b64encode(plot_counterfactual_curves(cf)).decode("ascii"),
        "counterfactual_image_b64": to_b64_png(display_resize(cf["cf_image"])) if cf["cf_image"] is not None else None,
        "xai_method": xai_label,
        "model_type": model_type,
        "model_status": "demo" if getattr(model, "is_demo", False) else "checkpoint",
        "model_test_metrics": meta.get("test_metrics"),
    }


@app.route("/generate_pdf", methods=["POST"])
def generate_pdf():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or "class_name" not in data:
        return bad_request("PDF için /predict yanıtı (JSON) gönderilmeli.")
    try:
        from web.pdf_generator import generate_clinical_report
        pdf_bytes = generate_clinical_report(data)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return bad_request(f"PDF oluşturma hatası: {e}", 500)
    return jsonify({"pdf_b64": base64.b64encode(pdf_bytes).decode("ascii")})


@app.errorhandler(413)
def too_large(_):
    return bad_request("Dosya 32 MB sınırını aşıyor.", 413)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5050))
    print("\n" + "=" * 60 + f"\n  XAI-GYN Web Arayüzü  →  http://localhost:{port}\n" + "=" * 60 + "\n")
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
