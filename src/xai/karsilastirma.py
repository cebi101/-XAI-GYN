"""
XAI-GYN | src/xai/karsilastirma.py
XAI yöntemlerinin (Grad-CAM, LIME, SHAP) test setinde sayısal karşılaştırması
ve karşı-olgusal analizin test setine uygulanması.

Ölçütler:
  • Silme (deletion) AUC   ↓ : Haritanın en önemli dediği pikseller sırayla bulanık
                               karşılıklarıyla değiştirilir; tahmin edilen sınıfın olasılığı
                               ne kadar hızlı düşerse açıklama o kadar "sadık"tır (küçük = iyi).
  • Ekleme (insertion) AUC ↑ : Bulanık görüntüye en önemli pikseller sırayla geri eklenir;
                               olasılık ne kadar hızlı yükselirse o kadar iyi (büyük = iyi).
  • Çekirdek odağı          : Haritanın en yoğun %20'lik kısmının ne kadarı hücre çekirdeğinde?
                               "Kaldıraç" = bu oran / çekirdeğin görüntüdeki alan oranı
                               (1 = şans düzeyi, >1 = çekirdeğe şanstan fazla odaklanıyor).
  • Uyum                    : Yöntem çiftleri arasında Spearman korelasyonu ve en yoğun %20 IoU.
  • Süre                    : Görüntü başına saniye.
Referans olarak rastgele bir harita da aynı ölçütlerle değerlendirilir.

Kullanım:
  python -m src.xai.karsilastirma --model efficientnet           # tüm test seti
  python -m src.xai.karsilastirma --model efficientnet --n 40    # hızlı deneme
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from itertools import combinations
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.dataset import DEFAULT_IMAGE_DIR, load_splits  # noqa: E402
from src.evaluate import save_json  # noqa: E402
from src.model import get_device, load_checkpoint  # noqa: E402
from src.preprocess import IMAGE_SIZE, denormalize, pil_to_tensor  # noqa: E402
from src.segmentation import pseudo_masks  # noqa: E402
from src.xai.counterfactual import PERTURBATIONS, counterfactual_analysis  # noqa: E402
from src.xai.gradcam import GradCAM, gradcam_map  # noqa: E402
from src.xai.lime_explain import lime_explain  # noqa: E402
from src.xai.shap_explain import load_background, shap_explain  # noqa: E402

METHODS = ["Grad-CAM", "LIME", "SHAP", "Rastgele"]
STEPS = 20
TOP = 0.2


def _blur_baseline(x: torch.Tensor) -> torch.Tensor:
    from torchvision.transforms.functional import gaussian_blur
    return gaussian_blur(x, kernel_size=[51, 51], sigma=[15.0, 15.0])


@torch.no_grad()
def deletion_insertion(model, x: torch.Tensor, heat: np.ndarray, target: int, rng: np.random.Generator):
    """x: [1,3,H,W]; heat: [H,W]. Döndürür: (silme AUC, ekleme AUC, silme eğrisi, ekleme eğrisi)."""
    H, W = heat.shape
    order = np.argsort(-(heat.ravel() + rng.random(H * W) * 1e-6))   # eşitlikleri rastgele böl
    masks = np.zeros((STEPS + 1, H * W), np.float32)
    for k in range(STEPS + 1):
        masks[k, order[: int(round(H * W * k / STEPS))]] = 1.0
    m = torch.from_numpy(masks.reshape(STEPS + 1, 1, H, W)).to(x.device)
    base = _blur_baseline(x)
    dele = x * (1 - m) + base * m
    ins = base * (1 - m) + x * m
    p_del = torch.softmax(model(dele), 1)[:, target].float().cpu().numpy()
    p_ins = torch.softmax(model(ins), 1)[:, target].float().cpu().numpy()
    dx = 1.0 / STEPS
    trap = getattr(np, "trapezoid", None) or np.trapz   # numpy 2'de adı trapezoid
    return float(trap(p_del, dx=dx)), float(trap(p_ins, dx=dx)), p_del, p_ins


def nucleus_focus(heat: np.ndarray, nucleus: np.ndarray):
    top = heat >= np.quantile(heat, 1 - TOP)
    inside = float((top & nucleus).sum() / max(top.sum(), 1))
    area = float(nucleus.mean())
    return inside, (inside / area if area > 0 else float("nan"))


def top_iou(a: np.ndarray, b: np.ndarray) -> float:
    ta, tb = a >= np.quantile(a, 1 - TOP), b >= np.quantile(b, 1 - TOP)
    return float((ta & tb).sum() / max((ta | tb).sum(), 1))


def run(model_type: str = "efficientnet", n: int = 0, lime_samples: int = 500, shap_samples: int = 50,
        out_dir: Path = ROOT / "sonuclar" / "xai", seed: int = 42, checkpoint: str = None):
    device = get_device()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = checkpoint or str(ROOT / "models" / "checkpoints" / f"{model_type}_best.pth")
    model = load_checkpoint(checkpoint, device=device)
    use_clahe = model.meta.get("use_clahe", True)
    thr = float(model.meta.get("threshold", 0.5))

    te = load_splits()
    te = te[te.split == "test"].reset_index(drop=True)
    if n and n < len(te):   # sınıf oranını koruyarak alt örnek
        te = pd.concat([g.sample(max(1, round(n * len(g) / len(te))), random_state=seed)
                        for _, g in te.groupby("label")]).reset_index(drop=True)
    background = load_background(use_clahe=use_clahe)
    rng = np.random.default_rng(seed)

    rows, cf_rows, curves = [], [], {m: {"silme": [], "ekleme": []} for m in METHODS}
    examples, n_examples = [], {0: 0, 1: 0}
    t_all = time.time()
    for i, r in te.iterrows():
        pil = Image.open(DEFAULT_IMAGE_DIR / r.file).convert("RGB")
        rgb = np.array(pil)
        x = pil_to_tensor(pil, use_clahe=use_clahe).to(device)
        with torch.no_grad():
            p_mal = float(torch.softmax(model(x), 1)[0, 1])
        pred = int(p_mal >= thr)

        maps, times = {}, {}
        t = time.time()
        maps["Grad-CAM"] = GradCAM.resize_heatmap(gradcam_map(model, x, pred), (IMAGE_SIZE, IMAGE_SIZE))
        times["Grad-CAM"] = time.time() - t
        t = time.time()
        lr = lime_explain(model, pil, num_samples=lime_samples, class_idx=pred, seed=seed)
        times["LIME"] = time.time() - t
        maps["LIME"] = lr["heatmap"] if "error" not in lr else np.zeros((IMAGE_SIZE, IMAGE_SIZE), np.float32)
        t = time.time()
        sr = shap_explain(model, pil, background_images=background, n_evals=shap_samples, class_idx=pred, seed=seed)
        times["SHAP"] = time.time() - t
        maps["SHAP"] = sr["importance_map"] if "error" not in sr else np.zeros((IMAGE_SIZE, IMAGE_SIZE), np.float32)
        maps["Rastgele"] = cv2.GaussianBlur(rng.random((IMAGE_SIZE, IMAGE_SIZE)).astype(np.float32), (0, 0), 8)
        times["Rastgele"] = 0.0

        _, nuc, _ = pseudo_masks(rgb, size=IMAGE_SIZE)
        row = {"file": r.file, "cell_class": r.cell_class, "y_true": int(r.label_idx), "pred": pred,
               "prob_malign": p_mal}
        for mth in METHODS:
            d, ins, cd, ci = deletion_insertion(model, x, maps[mth], pred, rng)
            curves[mth]["silme"].append(cd)
            curves[mth]["ekleme"].append(ci)
            foc, lift = nucleus_focus(maps[mth], nuc)
            row.update({f"{mth}_silme": d, f"{mth}_ekleme": ins, f"{mth}_cekirdek_odagi": foc,
                        f"{mth}_kaldirac": lift, f"{mth}_sure_s": times[mth]})
        small = {m: cv2.resize(maps[m], (28, 28), interpolation=cv2.INTER_AREA).ravel() for m in METHODS[:3]}
        for a, b in combinations(METHODS[:3], 2):
            rho = spearmanr(small[a], small[b]).correlation if small[a].std() > 0 and small[b].std() > 0 else 0.0
            row[f"spearman_{a}_{b}"] = float(rho) if np.isfinite(rho) else 0.0
            row[f"iou_{a}_{b}"] = top_iou(maps[a], maps[b])
        rows.append(row)

        cf = counterfactual_analysis(model, rgb, threshold=thr, device=device)
        cfr = {"file": r.file, "cell_class": r.cell_class, "y_true": int(r.label_idx), "pred": pred,
               "dayaniklilik": cf["dayaniklilik"]}
        for k, c in cf["egriler"].items():
            cfr[f"{k}_degisim"] = c["karar_degisim_seviyesi"]
        cf_rows.append(cfr)

        if n_examples[pred] < 4:   # 4 benign + 4 malign tahmin örneği
            n_examples[pred] += 1
            examples.append((r, rgb, x, maps, nuc, pred, p_mal))
        if (i + 1) % 10 == 0 or i == len(te) - 1:
            print(f"[XAI] {i + 1}/{len(te)} görüntü | geçen süre {(time.time() - t_all) / 60:.1f} dk", flush=True)

    df = pd.DataFrame(rows)
    cfdf = pd.DataFrame(cf_rows)
    df.to_csv(out_dir / f"{model_type}_xai_goruntu_bazli.csv", index=False)
    cfdf.to_csv(out_dir / f"{model_type}_karsi_olgusal_test.csv", index=False)

    summary = {"model": model_type, "n_goruntu": int(len(df)), "lime_ornek": lime_samples,
               "shap_ornek": shap_samples, "yontemler": {}, "uyum": {}, "karsi_olgusal": {}}
    for mth in METHODS:
        summary["yontemler"][mth] = {
            "silme_auc_ort": float(df[f"{mth}_silme"].mean()),
            "ekleme_auc_ort": float(df[f"{mth}_ekleme"].mean()),
            "cekirdek_odagi_ort": float(df[f"{mth}_cekirdek_odagi"].mean()),
            "kaldirac_ortanca": float(df[f"{mth}_kaldirac"].median()),
            "sure_s_ort": float(df[f"{mth}_sure_s"].mean()),
        }
    for a, b in combinations(METHODS[:3], 2):
        summary["uyum"][f"{a} – {b}"] = {"spearman_ort": float(df[f"spearman_{a}_{b}"].mean()),
                                        "iou_ort": float(df[f"iou_{a}_{b}"].mean())}
    for p in PERTURBATIONS:
        col = pd.to_numeric(cfdf[f"{p.key}_degisim"], errors="coerce")
        summary["karsi_olgusal"][p.name_tr] = {
            "karar_degisen_oran": float(col.notna().mean()),
            "kucuk_degisimle_oran_(<=%20)": float((col.fillna(9) <= 0.2).mean()),
            "benign_tahminlerde_degisen": float(col[cfdf.pred == 0].notna().mean()) if (cfdf.pred == 0).any() else None,
            "malign_tahminlerde_degisen": float(col[cfdf.pred == 1].notna().mean()) if (cfdf.pred == 1).any() else None,
            "ortanca_degisim_seviyesi": float(col.dropna().median()) if col.notna().any() else None,
        }
    summary["karsi_olgusal_ortalama_dayaniklilik"] = float(cfdf["dayaniklilik"].mean())
    summary["toplam_sure_dk"] = (time.time() - t_all) / 60
    save_json(summary, out_dir / f"{model_type}_xai_karsilastirma.json")
    _write_table(summary, out_dir / f"{model_type}_xai_karsilastirma.md")
    _plot_curves(curves, out_dir / f"{model_type}_silme_ekleme_egrileri.png")
    _plot_examples(examples, use_clahe, out_dir / f"{model_type}_xai_ornekler.png")
    print(open(out_dir / f"{model_type}_xai_karsilastirma.md", encoding="utf-8").read())
    return summary


def _write_table(s, path):
    L = [f"# XAI karşılaştırması — {s['model']} ({s['n_goruntu']} test görüntüsü)", "",
         "| Yöntem | Silme AUC ↓ | Ekleme AUC ↑ | Çekirdek odağı | Kaldıraç (ortanca) | Süre (s/görüntü) |",
         "|---|---|---|---|---|---|"]
    for m, v in s["yontemler"].items():
        L.append(f"| {m} | {v['silme_auc_ort']:.3f} | {v['ekleme_auc_ort']:.3f} | %{v['cekirdek_odagi_ort'] * 100:.1f} | "
                 f"{v['kaldirac_ortanca']:.2f} | {v['sure_s_ort']:.2f} |")
    L += ["", "| Yöntem çifti | Spearman (ort.) | En yoğun %20 IoU (ort.) |", "|---|---|---|"]
    for k, v in s["uyum"].items():
        L.append(f"| {k} | {v['spearman_ort']:.3f} | {v['iou_ort']:.3f} |")
    L += ["", "## Karşı-olgusal analiz (test seti)", "",
          "| Değişiklik | Kararı değişen görüntü | Küçük değişiklikle (≤%20) | Ortanca değişim şiddeti |",
          "|---|---|---|---|"]
    for k, v in s["karsi_olgusal"].items():
        med = "–" if v["ortanca_degisim_seviyesi"] is None else f"%{v['ortanca_degisim_seviyesi'] * 100:.0f}"
        L.append(f"| {k} | %{v['karar_degisen_oran'] * 100:.1f} | %{v['kucuk_degisimle_oran_(<=%20)'] * 100:.1f} | {med} |")
    L.append(f"\nOrtalama dayanıklılık (karar değişmeyen değişiklik türü oranı): "
             f"%{s['karsi_olgusal_ortalama_dayaniklilik'] * 100:.1f}")
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


def _plot_curves(curves, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xs = np.linspace(0, 100, STEPS + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for m, c in curves.items():
        axes[0].plot(xs, np.mean(c["silme"], 0), label=m, ls="--" if m == "Rastgele" else "-")
        axes[1].plot(xs, np.mean(c["ekleme"], 0), label=m, ls="--" if m == "Rastgele" else "-")
    axes[0].set(title="Silme testi (hızlı düşen daha iyi)", xlabel="Silinen piksel (%)",
                ylabel="Tahmin edilen sınıfın olasılığı")
    axes[1].set(title="Ekleme testi (hızlı yükselen daha iyi)", xlabel="Eklenen piksel (%)")
    for a in axes:
        a.grid(alpha=0.3)
        a.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _plot_examples(examples, use_clahe, path):
    if not examples:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = ["Girdi (CLAHE)", "Grad-CAM", "LIME", "SHAP", "Çekirdek maskesi"]
    fig, axes = plt.subplots(len(examples), len(cols), figsize=(2.3 * len(cols), 2.3 * len(examples)))
    for i, (r, rgb, x, maps, nuc, pred, p) in enumerate(examples):
        base = denormalize(x[0])
        tiles = [base] + [GradCAM.overlay_on_image(base, maps[m], 0.45) for m in METHODS[:3]]
        cnt = base.copy()
        cs, _ = cv2.findContours(nuc.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(cnt, cs, -1, (255, 0, 0), 2)
        tiles.append(cnt)
        for j, t in enumerate(tiles):
            ax = axes[i, j]
            ax.imshow(t)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(cols[j], fontsize=9)
        axes[i, 0].set_ylabel(f"{r.cell_class}\ngerçek {'M' if r.label_idx else 'B'} / tahmin {'M' if pred else 'B'}\n"
                              f"p(malign)={p:.2f}", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="XAI yöntemleri karşılaştırması")
    ap.add_argument("--model", default="efficientnet", choices=["efficientnet", "resnet50"])
    ap.add_argument("--n", type=int, default=0, help="0 = tüm test seti")
    ap.add_argument("--lime_samples", type=int, default=500)
    ap.add_argument("--shap_samples", type=int, default=50)
    ap.add_argument("--out_dir", default=str(ROOT / "sonuclar" / "xai"))
    ap.add_argument("--checkpoint", default=None)
    a = ap.parse_args()
    run(a.model, a.n, a.lime_samples, a.shap_samples, Path(a.out_dir), checkpoint=a.checkpoint)


if __name__ == "__main__":
    main()
