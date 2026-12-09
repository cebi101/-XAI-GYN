"""
XAI-GYN | demo_inference.py
Komut satırından tek görüntü analizi: tahmin + Grad-CAM + U-Net + karşı-olgusal analiz.

Kullanım:
    python demo_inference.py --image "veri setleri/celler_150200/CIS02001.JPG"   # test setinden
    python demo_inference.py --image hucre.jpg --model resnet50 --save cikti/gradcam.png
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser(description="XAI-GYN — Pap smear hücre analizi (CLI)")
    ap.add_argument("--image", required=True, help="Analiz edilecek görüntü")
    ap.add_argument("--model", default="efficientnet", choices=["efficientnet", "resnet50"])
    ap.add_argument("--save", default=None, help="Grad-CAM karşılaştırma görseli kayıt yolu")
    ap.add_argument("--cf_plot", default=None, help="Karşı-olgusal eğri grafiği kayıt yolu")
    args = ap.parse_args()

    import numpy as np
    from PIL import Image
    from src.model import get_device, load_checkpoint
    from src.xai.counterfactual import counterfactual_analysis, plot_counterfactual_curves
    from src.xai.gradcam import analyze_image

    ckpt = ROOT / "models" / "checkpoints" / f"{args.model}_best.pth"
    if not ckpt.exists():
        sys.exit(f"Model dosyası yok: {ckpt}\nÖnce eğitin: python -m src.train --model {args.model}")
    device = get_device()
    model = load_checkpoint(str(ckpt), device=device)

    pil = Image.open(args.image).convert("RGB")
    r = analyze_image(model, pil, save_path=args.save)
    print("\n" + "─" * 60)
    print(f"  TAHMİN : {r['class_name']}  (güven %{r['confidence'] * 100:.1f})")
    print(f"  Benign / Malign: %{r['probabilities'][0] * 100:.1f} / %{r['probabilities'][1] * 100:.1f}")
    print("─" * 60 + "\n" + r["explanation"])

    unet_path = ROOT / "models" / "checkpoints" / "unet_best.pth"
    if unet_path.exists():
        from src.models.unet import get_unet_model
        from src.segmentation import segment
        s = segment(get_unet_model(device=device, pretrained_path=str(unet_path)), np.array(pil), device)
        print(f"\nU-Net: N/C (çekirdek/hücre) alan oranı = {s['nc_ratio']:.2f}")

    cf = counterfactual_analysis(model, pil, device=device)
    print("\n" + cf["metin"])
    if args.cf_plot:
        plot_counterfactual_curves(cf, args.cf_plot)
        print(f"\nKarşı-olgusal grafik: {args.cf_plot}")
    if args.save:
        print(f"Grad-CAM görseli: {args.save}")


if __name__ == "__main__":
    main()
