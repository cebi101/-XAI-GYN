"""
XAI-GYN | web/pdf_generator.py
/predict yanıtından A4 PDF analiz raporu üretir (ReportLab).

Türkçe karakterler için matplotlib ile gelen DejaVuSans yazı tipi kullanılır
(ReportLab'ın varsayılan Helvetica'sı ğ, ş, ı gibi harfleri basamaz).
"""

from __future__ import annotations

import base64
import datetime
import io
from pathlib import Path
from typing import Dict, Optional

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

FONT, FONT_BOLD = "Helvetica", "Helvetica-Bold"


def _register_fonts() -> None:
    """DejaVuSans'ı bulup kaydeder; bulunamazsa Helvetica'ya düşer."""
    global FONT, FONT_BOLD
    if FONT == "DejaVu":
        return
    try:
        import matplotlib
        ttf = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        pdfmetrics.registerFont(TTFont("DejaVu", str(ttf / "DejaVuSans.ttf")))
        pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(ttf / "DejaVuSans-Bold.ttf")))
        FONT, FONT_BOLD = "DejaVu", "DejaVu-Bold"
    except Exception as e:
        print(f"[PDF] DejaVu yazı tipi bulunamadı, Helvetica kullanılacak: {e}")


def _image(b64: Optional[str]) -> Optional[ImageReader]:
    if not b64:
        return None
    try:
        return ImageReader(io.BytesIO(base64.b64decode(b64)))
    except Exception:
        return None


def _safe(text: str) -> str:
    """Yazı tipi Helvetica'ya düştüyse emoji/Türkçe harfleri sadeleştir."""
    if FONT != "Helvetica":
        return "".join(ch for ch in text if ord(ch) < 0x2600 or ch in "•→≈")
    tr = str.maketrans("ğüşöçıİĞÜŞÖÇ", "gusociIGUSOC")
    return "".join(ch for ch in text.translate(tr) if ord(ch) < 128)


class _Writer:
    """Sayfa sonuna gelince yeni sayfa açan basit satır yazıcı."""

    def __init__(self, c: canvas.Canvas):
        self.c = c
        self.w, self.h = A4
        self.y = self.h - 2 * cm

    def need(self, height: float):
        if self.y - height < 2 * cm:
            self._footer()
            self.c.showPage()
            self.y = self.h - 2 * cm

    def _footer(self):
        self.c.setFont(FONT, 8)
        self.c.setFillColorRGB(0.45, 0.45, 0.45)
        self.c.drawString(2 * cm, 1.2 * cm, _safe(
            "UYARI: Araştırma/eğitim amaçlı prototiptir; klinik tanı aracı değildir. Uzman görüşü alınmalıdır."))

    def text(self, s: str, size: int = 10, bold: bool = False, color=(0.15, 0.15, 0.15), gap: float = 0.15):
        font = FONT_BOLD if bold else FONT
        maxw = self.w - 4 * cm
        for para in _safe(s).split("\n"):
            words, line = para.split(" "), ""
            lines = []
            for wd in words:
                trial = (line + " " + wd).strip()
                if self.c.stringWidth(trial, font, size) <= maxw:
                    line = trial
                else:
                    lines.append(line)
                    line = wd
            lines.append(line)
            for ln in lines:
                self.need(size * 0.045 * cm + 0.2 * cm)
                self.c.setFont(font, size)
                self.c.setFillColorRGB(*color)
                self.c.drawString(2 * cm, self.y, ln)
                self.y -= size * 0.05 * cm
        self.y -= gap * cm

    def images(self, items, size: float = 5.2 * cm):
        items = [(img, lbl) for img, lbl in items if img is not None]
        if not items:
            return
        dims = []
        for img, _ in items:
            iw, ih = img.getSize()
            s = min(size / iw, size / ih)
            dims.append((iw * s, ih * s))
        row_h = max(h for _, h in dims)
        self.need(row_h + 1.0 * cm)
        x = 2 * cm
        for (img, label), (dw, dh) in zip(items, dims):
            self.c.drawImage(img, x, self.y - dh, width=dw, height=dh)
            self.c.setFont(FONT, 8)
            self.c.setFillColorRGB(0.3, 0.3, 0.3)
            self.c.drawString(x, self.y - row_h - 0.4 * cm, _safe(label))
            x += size + 0.4 * cm
        self.y -= row_h + 1.4 * cm

    def finish(self):
        self._footer()
        self.c.save()


def generate_clinical_report(d: Dict) -> bytes:
    _register_fonts()
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    c.setTitle("XAI-GYN Analiz Raporu")
    w = _Writer(c)

    w.text("XAI-GYN — Pap Smear Hücre Analiz Raporu", 18, bold=True, color=(0.1, 0.2, 0.35), gap=0.1)
    c.setStrokeColorRGB(0.3, 0.6, 0.9)
    c.setLineWidth(1.5)
    c.line(2 * cm, w.y, w.w - 2 * cm, w.y)
    w.y -= 0.5 * cm

    probs = d.get("probabilities", {})
    model_name = {"efficientnet": "EfficientNet-B0", "resnet50": "ResNet50"}.get(d.get("model_type"), "?")
    w.text(f"Tarih/Saat: {datetime.datetime.now():%d.%m.%Y %H:%M}")
    w.text(f"Model: {model_name} ({'eğitilmiş' if d.get('model_status') == 'checkpoint' else 'DEMO — sonuçlar anlamsız'})"
           f"   |   XAI yöntemi: {d.get('xai_method', '?')}")
    is_m = d.get("class_idx") == 1
    w.text(f"Sonuç: {d.get('class_name', '?')}  —  malign olasılığı %{probs.get('malign', '?')}, "
           f"benign olasılığı %{probs.get('benign', '?')} (karar eşiği %{float(d.get('threshold', 0.5)) * 100:.0f})",
           12, bold=True, color=(0.75, 0.1, 0.1) if is_m else (0.1, 0.5, 0.2))
    seg = d.get("segmentation")
    if seg:
        w.text(f"N/C (çekirdek/hücre) alan oranı: {seg.get('nc_ratio')}   |   Grad-CAM dikkatinin çekirdekte olan payı: "
               f"%{float(seg.get('gradcam_nucleus_focus', 0)) * 100:.0f}")
    tm = d.get("model_test_metrics")
    if tm:
        w.text(f"Modelin ayrı test setindeki başarımı: doğruluk %{tm['accuracy'] * 100:.1f}, AUC {tm['auc_roc']:.3f}, "
               f"duyarlılık %{tm['sensitivity'] * 100:.1f}, özgüllük %{tm['specificity'] * 100:.1f}", 9,
               color=(0.35, 0.35, 0.35))
    w.y -= 0.2 * cm

    w.text("Görüntüler", 13, bold=True, color=(0.1, 0.2, 0.35))
    w.images([(_image(d.get("original_b64")), "Orijinal"),
              (_image(d.get("heatmap_b64")), "Grad-CAM ısı haritası"),
              (_image(d.get("overlay_b64")), f"Bindirme ({d.get('xai_method', 'XAI')})")])
    ek = (d.get("counterfactual") or {}).get("en_kucuk_degisim") or {}
    cf_label = "Kararı değiştiren en küçük değişiklik"
    if ek.get("ad") is not None and ek.get("seviye") is not None:
        cf_label = f"Kararı çeviren: {ek['ad']} %{float(ek['seviye']) * 100:.0f}"
    w.images([(_image(d.get("segmentation_b64")), "U-Net: hücre (yeşil) / çekirdek (kırmızı)"),
              (_image(d.get("counterfactual_image_b64")), cf_label)])

    w.text("Açıklama", 13, bold=True, color=(0.1, 0.2, 0.35))
    w.text(d.get("explanation", ""), 9)

    cf_plot = _image(d.get("counterfactual_plot_b64"))
    if cf_plot is not None:
        pw, ph = cf_plot.getSize()
        w.need(11 * cm * ph / pw + 2.5 * cm)   # başlık grafikten ayrı sayfada kalmasın
        w.text("Karşı-olgusal analiz eğrileri", 13, bold=True, color=(0.1, 0.2, 0.35))
        w.images([(cf_plot, "Değişiklik şiddetine göre malign olasılığı")], size=11 * cm)

    w.finish()
    return buf.getvalue()
