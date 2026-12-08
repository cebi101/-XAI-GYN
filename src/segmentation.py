"""
XAI-GYN | src/segmentation.py
U-Net ile hücre segmentasyonu: arka plan / sitoplazma / çekirdek.

ÖNEMLİ — Maske kaynağı:
    Veri setinde uzman tarafından çizilmiş maske YOKTUR. Eğitim maskeleri klasik
    görüntü işlemeyle otomatik üretilir (`pseudo_masks`): LAB renk uzayında
    koyuluk + mor/mavi boya özelliği, çok seviyeli Otsu eşikleme, biçim (dolgunluk)
    ve merkez önceliği. U-Net bu "sözde etiketlerden" öğrenir. Dice skorları
    uzman maskesine göre değil, bu otomatik maskelere göre ölçülür.

Klinik bağlam:
    Çekirdek / hücre alan oranı (N/C oranı) displazide artar. Segmentasyon bu oranı
    ölçmeyi ve Grad-CAM dikkatinin çekirdekte olup olmadığını kontrol etmeyi sağlar.

Kullanım:
    python -m src.segmentation --epochs 40       # U-Net eğit + test setinde ölç
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage as ndi
from skimage.filters import threshold_multiotsu, threshold_otsu
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.dataset import DEFAULT_IMAGE_DIR, load_splits, make_loader  # noqa: E402
from src.models.unet import UNet  # noqa: E402

SEG_SIZE = 128
SEG_CLASSES = ["arka_plan", "sitoplazma", "cekirdek"]
COLOR_WEIGHT = 0.7          # mor/mavi boya özelliğinin ağırlığı (görsel kontrolle seçildi)
UNET_CKPT = ROOT / "models" / "checkpoints" / "unet_best.pth"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ─────────────────────────────────────
# 1) Otomatik (sözde) maske üretimi
# ─────────────────────────────────────
def _solidity(mask: np.ndarray) -> float:
    """Dolgunluk: alan / dışbükey zarf alanı (çekirdek ~1, ince kenar parçası küçük)."""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return 0.0
    c = max(cs, key=cv2.contourArea)
    hull = cv2.contourArea(cv2.convexHull(c))
    return float(cv2.contourArea(c) / hull) if hull > 0 else 0.0


def nucleus_feature(img_rgb: np.ndarray) -> np.ndarray:
    """Koyuluk + mor/mavi renk: Pap boyasında çekirdek koyu mor-mavi, sitoplazma yeşil/pembe."""
    lab = cv2.GaussianBlur(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB), (5, 5), 0).astype(np.float32)
    d = (255 - lab[..., 0]) + COLOR_WEIGHT * ((lab[..., 1] - 128) - (lab[..., 2] - 128))
    return cv2.normalize(d, None, 0, 255, cv2.NORM_MINMAX)


def pseudo_masks(rgb: np.ndarray, size: int = SEG_SIZE) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Tek hücre görüntüsünden çekirdek ve hücre maskesi üretir (klasik yöntem).

    Returns: (yeniden boyutlanmış RGB [size,size,3], çekirdek maskesi bool, hücre maskesi bool)
    """
    img = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    D = nucleus_feature(img)
    try:
        t1, t2 = threshold_multiotsu(D, classes=3)
    except ValueError:
        t1 = t2 = threshold_otsu(D)

    yy, xx = np.mgrid[:size, :size]
    c = (size - 1) / 2
    dist2 = ((yy - c) ** 2 + (xx - c) ** 2) / (0.35 * size) ** 2   # merkez önceliği
    k3 = np.ones((3, 3), np.uint8)

    def best(mask, min_area, min_sol):
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, k3)
        mask = ndi.binary_fill_holes(mask)
        lab, n = ndi.label(mask)
        out, best_score = None, -1.0
        for i in range(1, n + 1):
            comp = lab == i
            area = comp.sum()
            if area < min_area:
                continue
            sol = _solidity(comp)
            if sol < min_sol:
                continue
            score = area * np.exp(-dist2[comp].mean()) * sol ** 3
            if score > best_score:
                out, best_score = comp, score
        return out

    min_area = 0.002 * size * size
    nuc = best(D > t2, min_area, 0.75)
    if nuc is None:
        nuc = best(D > t2, min_area, 0.0)
    if nuc is None:
        nuc = best(D > t1, min_area, 0.0)
    if nuc is None:
        nuc = np.zeros((size, size), bool)

    # İkinci tur: seçilen bölgenin içinde belirgin biçimde daha koyu, dolgun bir çekirdek var mı?
    for _ in range(2):
        if nuc.sum() < 4 * min_area:
            break
        t = threshold_otsu(D[nuc])
        sub = best(nuc & (D > t), min_area, 0.8)
        if sub is None or not (nuc & ~sub).any():
            break
        contrast = D[sub].mean() - D[nuc & ~sub].mean()
        if contrast > 30 and sub.sum() < 0.6 * nuc.sum():
            nuc = sub
        else:
            break

    ell = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    nuc = ndi.binary_fill_holes(cv2.morphologyEx(nuc.astype(np.uint8), cv2.MORPH_CLOSE, ell).astype(bool))
    cell = best(D > t1, 0.01 * size * size, 0.0)
    cell = nuc.copy() if cell is None else (ndi.binary_fill_holes(cell) | nuc)
    return img, nuc, cell


def to_label_map(nuc: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """0 = arka plan, 1 = sitoplazma, 2 = çekirdek."""
    lm = np.zeros(nuc.shape, np.uint8)
    lm[cell] = 1
    lm[nuc] = 2
    return lm


def nc_ratio(label_map: np.ndarray) -> float:
    """Çekirdek / hücre alan oranı (hücre = sitoplazma + çekirdek)."""
    nuc = (label_map == 2).sum()
    cell = (label_map >= 1).sum()
    return float(nuc / cell) if cell > 0 else 0.0


# ─────────────────────────────────────
# 2) Dataset
# ─────────────────────────────────────
class SegDataset(Dataset):
    """Görüntü + otomatik maske çiftleri (maskeler bir kez üretilip bellekte tutulur)."""

    def __init__(self, df: pd.DataFrame, image_dir=DEFAULT_IMAGE_DIR, augment: bool = False):
        self.augment = augment
        self.items = []
        for f in df["file"]:
            rgb = cv2.cvtColor(cv2.imread(str(Path(image_dir) / f)), cv2.COLOR_BGR2RGB)
            img, nuc, cell = pseudo_masks(rgb)
            self.items.append((img, to_label_map(nuc, cell)))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img, lm = self.items[i]
        if self.augment:
            k = np.random.randint(4)
            img, lm = np.rot90(img, k), np.rot90(lm, k)
            if np.random.rand() < 0.5:
                img, lm = img[:, ::-1], lm[:, ::-1]
            if np.random.rand() < 0.5:   # hafif parlaklık/kontrast
                a, b = np.random.uniform(0.85, 1.15), np.random.uniform(-15, 15)
                img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
        x = (np.ascontiguousarray(img).astype(np.float32) / 255.0 - MEAN) / STD
        return torch.from_numpy(x.transpose(2, 0, 1)), torch.from_numpy(np.ascontiguousarray(lm).astype(np.int64))


def image_to_tensor(rgb: np.ndarray, size: int = SEG_SIZE) -> torch.Tensor:
    img = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    x = (img.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0)


# ─────────────────────────────────────
# 3) Kayıp ve metrikler
# ─────────────────────────────────────
def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    probs = torch.softmax(logits, 1)
    onehot = F.one_hot(target, probs.shape[1]).permute(0, 3, 1, 2).float()
    inter = (probs * onehot).sum((0, 2, 3))
    denom = probs.sum((0, 2, 3)) + onehot.sum((0, 2, 3))
    return 1 - ((2 * inter + eps) / (denom + eps))[1:].mean()   # arka plan hariç


def dice_scores(pred: np.ndarray, target: np.ndarray) -> Dict[str, float]:
    """Çekirdek ve bütün hücre için Dice (1 = tam örtüşme)."""
    out = {}
    for name, fn in (("cekirdek", lambda m: m == 2), ("hucre", lambda m: m >= 1)):
        p, t = fn(pred), fn(target)
        s = p.sum() + t.sum()
        out[name] = float(2 * (p & t).sum() / s) if s > 0 else 1.0
    return out


# ─────────────────────────────────────
# 4) Eğitim
# ─────────────────────────────────────
def train_unet(epochs: int = 40, batch_size: int = 16, lr: float = 1e-3, base: int = 32,
               seed: int = 42, results_dir: Path = ROOT / "sonuclar" / "segmentasyon") -> Dict:
    from src.evaluate import save_json
    from src.model import get_device

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = get_device()
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    splits = load_splits()
    tv = splits[splits.split == "trainval"]
    tr_df, va_df = tv[tv.fold != 0], tv[tv.fold == 0]
    te_df = splits[splits.split == "test"].reset_index(drop=True)
    print(f"[U-Net] maskeler üretiliyor... (eğitim {len(tr_df)}, doğrulama {len(va_df)}, test {len(te_df)})",
          flush=True)
    tr_ds, va_ds, te_ds = SegDataset(tr_df, augment=True), SegDataset(va_df), SegDataset(te_df)

    model = UNet(n_channels=3, n_classes=3, bilinear=True, base=base).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    ce = nn.CrossEntropyLoss()
    tr_loader = make_loader(tr_ds, batch_size, shuffle=True, seed=seed)

    def evaluate(ds):
        model.eval()
        dices = []
        with torch.no_grad():
            for i in range(0, len(ds), 32):
                xs, ys = zip(*[ds[j] for j in range(i, min(i + 32, len(ds)))])
                pred = model(torch.stack(xs).to(device)).argmax(1).cpu().numpy()
                for p, y in zip(pred, ys):
                    dices.append(dice_scores(p, y.numpy()))
        return {k: float(np.mean([d[k] for d in dices])) for k in dices[0]}

    best, best_state, history = -1.0, None, []
    for ep in range(1, epochs + 1):
        model.train()
        t0, tot = time.time(), 0.0
        for x, y in tr_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            out = model(x)
            loss = ce(out, y) + dice_loss(out, y)
            loss.backward()
            opt.step()
            tot += loss.item() * x.size(0)
        sched.step()
        va = evaluate(va_ds)
        history.append({"epoch": ep, "train_loss": tot / len(tr_ds), **{f"val_dice_{k}": v for k, v in va.items()}})
        mark = ""
        if va["cekirdek"] > best:
            best, mark = va["cekirdek"], "  ✓"
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"[U-Net] epoch {ep:02d}/{epochs} | loss {tot / len(tr_ds):.4f} | val Dice çekirdek "
              f"{va['cekirdek']:.4f} hücre {va['hucre']:.4f}{mark} | {time.time() - t0:.1f}s", flush=True)

    model.load_state_dict(best_state)
    te = evaluate(te_ds)

    # N/C oranı: U-Net tahmininden, test setinde benign/malign ayırma gücü
    from sklearn.metrics import roc_auc_score
    model.eval()
    ratios_pred, ratios_pseudo = [], []
    with torch.no_grad():
        for i in range(len(te_ds)):
            x, y = te_ds[i]
            p = model(x[None].to(device)).argmax(1)[0].cpu().numpy()
            ratios_pred.append(nc_ratio(p))
            ratios_pseudo.append(nc_ratio(y.numpy()))
    y_te = te_df["label_idx"].values
    result = {
        "not": "Dice, uzman maskesine değil otomatik (sözde) maskelere göredir.",
        "epochs": epochs, "base_channels": base, "input_size": SEG_SIZE,
        "en_iyi_val_dice_cekirdek": best,
        "test_dice": te,
        "test_nc_orani_auc_unet": float(roc_auc_score(y_te, ratios_pred)),
        "test_nc_orani_auc_sozde_maske": float(roc_auc_score(y_te, ratios_pseudo)),
        "test_nc_orani_ortanca": {
            "benign": float(np.median(np.array(ratios_pred)[y_te == 0])),
            "malign": float(np.median(np.array(ratios_pred)[y_te == 1])),
        },
    }
    save_json(result, results_dir / "unet_sonuclari.json")
    pd.DataFrame(history).to_csv(results_dir / "unet_egitim_gecmisi.csv", index=False)
    pd.DataFrame({"file": te_df["file"], "cell_class": te_df["cell_class"], "y_true": y_te,
                  "nc_unet": ratios_pred, "nc_sozde": ratios_pseudo}).to_csv(results_dir / "test_nc_oranlari.csv",
                                                                             index=False)
    UNET_CKPT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": best_state, "n_classes": 3, "base": base, "bilinear": True, "size": SEG_SIZE,
                "classes": SEG_CLASSES, "mask_source": "otomatik (klasik görüntü işleme) sözde maske",
                "test_dice": te}, UNET_CKPT)
    print(f"[U-Net] TEST Dice çekirdek {te['cekirdek']:.4f} hücre {te['hucre']:.4f} | "
          f"N/C AUC {result['test_nc_orani_auc_unet']:.3f} -> {UNET_CKPT}", flush=True)
    save_examples(model, te_df, device, results_dir / "unet_test_ornekleri.jpg")
    return result


# ─────────────────────────────────────
# 5) Çıkarım (web / rapor)
# ─────────────────────────────────────
@torch.no_grad()
def segment(model, rgb: np.ndarray, device: str = "cpu") -> Dict:
    """
    Görüntüyü U-Net ile böler.

    Returns: {"label_map": [h,w] uint8 (orijinal boyutta), "nucleus": bool, "cell": bool, "nc_ratio": float}
    """
    model.eval()
    lm_small = model(image_to_tensor(rgb).to(device)).argmax(1)[0].cpu().numpy().astype(np.uint8)
    h, w = rgb.shape[:2]
    lm = cv2.resize(lm_small, (w, h), interpolation=cv2.INTER_NEAREST)
    return {"label_map": lm, "nucleus": lm == 2, "cell": lm >= 1, "nc_ratio": nc_ratio(lm_small)}


def draw_contours(rgb: np.ndarray, seg: Dict, thickness: int = 2) -> np.ndarray:
    """Hücre sınırı yeşil, çekirdek sınırı kırmızı çizilmiş kopya döndürür."""
    out = rgb.copy()
    for mask, color in ((seg["cell"], (40, 220, 90)), (seg["nucleus"], (255, 40, 40))):
        cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cs, -1, color, thickness)
    return out


def save_examples(model, df: pd.DataFrame, device: str, path: Path, per_class: int = 1) -> None:
    """Her hücre sınıfından örnek: üst satır otomatik maske, alt satır U-Net."""
    rows_top, rows_bot = [], []
    for code in ["SUPER", "INTER", "PARA", "CYL", "META_", "LET", "MOD", "SVAR", "CIS", "AIS"]:
        sub = df[df.cell_class == code]
        for f in sub["file"].head(per_class):
            rgb = cv2.cvtColor(cv2.imread(str(DEFAULT_IMAGE_DIR / f)), cv2.COLOR_BGR2RGB)
            img, nuc, cell = pseudo_masks(rgb)
            rows_top.append(draw_contours(img, {"nucleus": nuc, "cell": cell}, 1))
            rows_bot.append(draw_contours(img, segment(model, img, device), 1))
    if rows_top:
        grid = np.vstack([np.hstack(rows_top), np.hstack(rows_bot)])
        cv2.imwrite(str(path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))


def main():
    ap = argparse.ArgumentParser(description="U-Net segmentasyon eğitimi (otomatik maskelerle)")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--base", type=int, default=32)
    args = ap.parse_args()
    train_unet(epochs=args.epochs, batch_size=args.batch_size, base=args.base)


if __name__ == "__main__":
    main()
