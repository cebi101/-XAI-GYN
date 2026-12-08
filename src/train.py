"""
XAI-GYN | src/train.py
Eğitim: lam-gruplu 5 katlı çapraz doğrulama + ayrı test setinde son değerlendirme.

Akış:
  1) cv    : Her model (EfficientNet-B0, ResNet50) için 5 katlı çapraz doğrulama.
             Her katta en iyi epoch doğrulama AUC'sine göre seçilir (early stopping).
             Katların dışındaki (out-of-fold) tahminlerden Youden eşiği hesaplanır.
  2) final : Tüm eğitim+doğrulama verisiyle, çapraz doğrulamadaki en iyi epoch'ların
             ortancası kadar eğitilir; ayrı TEST setinde bir kez ölçülür.

Kullanım:
  python -m src.train --model all --mode all
  python -m src.train --model efficientnet --mode cv --epochs 30
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.dataset import DEFAULT_IMAGE_DIR, PapSmearDataset, load_splits, make_loader  # noqa: E402
from src.evaluate import (  # noqa: E402
    bootstrap_ci, compute_metrics, per_subclass_accuracy, plot_confusion_matrix,
    plot_history, predict_loader, print_metrics, save_json, youden_threshold,
)
from src.model import get_device, get_model, save_checkpoint  # noqa: E402
from src.preprocess import get_train_transform, get_val_transform  # noqa: E402

# ─────────────────────────────────────
# Konfigürasyon
# ─────────────────────────────────────
DEFAULT_CONFIG = {
    "image_dir": str(DEFAULT_IMAGE_DIR),
    "checkpoint_dir": str(ROOT / "models" / "checkpoints"),
    "results_dir": str(ROOT / "sonuclar"),
    "epochs": 30,                 # en fazla epoch (early stopping ile erken biter)
    "batch_size": 32,
    "learning_rate": {"efficientnet": 3e-4, "resnet50": 1e-4},
    "weight_decay": 1e-4,
    "patience": 8,                # doğrulama AUC'si bu kadar epoch iyileşmezse dur
    "n_folds": 5,
    "seed": 42,
    "use_clahe": True,
    "max_batches": None,          # duman testi için (ör. 2); normal eğitimde None
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _lr(cfg: Dict, model_type: str) -> float:
    lr = cfg["learning_rate"]
    return float(lr[model_type]) if isinstance(lr, dict) else float(lr)


def _empty_cache(device: str) -> None:
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()


# ─────────────────────────────────────
# Tek epoch
# ─────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer, device, max_batches: Optional[int] = None):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for b, (images, labels) in enumerate(loader):
        if max_batches is not None and b >= max_batches:
            break
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += images.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def validate(model, loader, criterion, device):
    """Doğrulama kaybı + (etiketler, malign olasılıkları)."""
    model.eval()
    total_loss, total = 0.0, 0
    ys, ps = [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        out = model(images)
        total_loss += criterion(out, labels).item() * images.size(0)
        total += images.size(0)
        ps.append(torch.softmax(out, 1)[:, 1].float().cpu().numpy())
        ys.append(labels.cpu().numpy())
    return total_loss / max(total, 1), np.concatenate(ys), np.concatenate(ps)


# ─────────────────────────────────────
# Bir eğitim koşusu
# ─────────────────────────────────────
def train_run(model_type: str, train_df: pd.DataFrame, val_df: Optional[pd.DataFrame], cfg: Dict,
              epochs: int, tag: str, device: str) -> Dict:
    """
    Bir modeli eğitir. val_df verilirse her epoch doğrulanır ve en iyi AUC'li ağırlıklar
    döndürülür (early stopping). val_df yoksa `epochs` kadar eğitilir, son ağırlıklar döner.
    """
    set_seed(cfg["seed"])
    tr_ds = PapSmearDataset.from_frame(train_df, cfg["image_dir"], get_train_transform(cfg["use_clahe"]))
    tr_loader = make_loader(tr_ds, cfg["batch_size"], shuffle=True, seed=cfg["seed"])
    va_loader = None
    if val_df is not None:
        va_ds = PapSmearDataset.from_frame(val_df, cfg["image_dir"], get_val_transform(cfg["use_clahe"]))
        va_loader = make_loader(va_ds, 64, shuffle=False)

    model = get_model(device=device, pretrained=True, model_type=model_type)
    criterion = nn.CrossEntropyLoss(weight=tr_ds.class_weights().to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=_lr(cfg, model_type), weight_decay=cfg["weight_decay"])
    # Kosinüs takvimi her koşuda aynı (T_max = en fazla epoch); final eğitim de aynı takvimi izler.
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg["epochs"], eta_min=1e-6)

    history: List[Dict] = []
    best = {"auc": -1.0, "loss": math.inf, "epoch": 0, "state": None, "y": None, "p": None}
    patience = 0
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, tr_loader, criterion, optimizer, device, cfg.get("max_batches"))
        scheduler.step()
        row = {"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc, "lr": optimizer.param_groups[0]["lr"]}
        msg = f"[{tag}] epoch {epoch:02d}/{epochs} | train loss {tr_loss:.4f} acc {tr_acc:.3f}"
        if va_loader is not None:
            va_loss, y, p = validate(model, va_loader, criterion, device)
            m = compute_metrics(y, p)
            row.update({"val_loss": va_loss, "val_auc": m["auc_roc"], "val_bal_acc": m["balanced_accuracy"],
                        "val_acc": m["accuracy"]})
            msg += f" | val loss {va_loss:.4f} AUC {m['auc_roc']:.4f} bal.acc {m['balanced_accuracy']:.3f}"
            improved = (m["auc_roc"] > best["auc"] + 1e-4) or (
                abs(m["auc_roc"] - best["auc"]) <= 1e-4 and va_loss < best["loss"])
            if improved:
                best.update(auc=m["auc_roc"], loss=va_loss, epoch=epoch, y=y, p=p,
                            state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
                patience = 0
                msg += "  ✓"
            else:
                patience += 1
        history.append(row)
        print(msg + f" | {time.time() - t0:.1f}s", flush=True)
        if va_loader is not None and patience >= cfg["patience"]:
            print(f"[{tag}] early stopping (en iyi epoch {best['epoch']}, AUC {best['auc']:.4f})", flush=True)
            break

    if va_loader is None:
        best.update(epoch=epochs, state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    else:
        model.load_state_dict(best["state"])
    best["model"] = model
    best["history"] = history
    return best


# ─────────────────────────────────────
# Çapraz doğrulama
# ─────────────────────────────────────
def cross_validate(model_type: str, cfg: Dict, folds: Optional[List[int]] = None) -> Dict:
    device = get_device()
    splits = load_splits()
    tv = splits[splits.split == "trainval"].reset_index(drop=True)
    out_dir = Path(cfg["results_dir"]) / "capraz_dogrulama"
    out_dir.mkdir(parents=True, exist_ok=True)
    folds = folds if folds is not None else list(range(cfg["n_folds"]))

    fold_metrics, oof_rows, best_epochs = [], [], []
    for k in folds:
        tr, va = tv[tv.fold != k], tv[tv.fold == k]
        print(f"\n=== {model_type} | kat {k + 1}/{cfg['n_folds']} | eğitim {len(tr)} doğrulama {len(va)} | {device} ===",
              flush=True)
        res = train_run(model_type, tr, va, cfg, cfg["epochs"], f"{model_type}-k{k}", device)
        m = compute_metrics(res["y"], res["p"])
        m.update(fold=k, best_epoch=res["epoch"])
        fold_metrics.append(m)
        best_epochs.append(res["epoch"])
        pd.DataFrame(res["history"]).to_csv(out_dir / f"{model_type}_kat{k}_gecmis.csv", index=False)
        plot_history(res["history"], str(out_dir / f"{model_type}_kat{k}_egitim_egrisi.png"),
                     f"{model_type} — kat {k}")
        for f, cc, y, p in zip(va["file"], va["cell_class"], res["y"], res["p"]):
            oof_rows.append({"file": f, "cell_class": cc, "fold": k, "y_true": int(y), "prob_malign": float(p)})
        del res
        _empty_cache(device)

    oof = pd.DataFrame(oof_rows)
    oof.to_csv(out_dir / f"{model_type}_oof_tahminler.csv", index=False)
    keys = ["accuracy", "balanced_accuracy", "auc_roc", "f1_malign", "f1_macro", "sensitivity", "specificity"]
    summary = {
        "model_type": model_type,
        "use_clahe": cfg["use_clahe"],
        "learning_rate": _lr(cfg, model_type),
        "folds": fold_metrics,
        "mean": {k: float(np.mean([m[k] for m in fold_metrics])) for k in keys},
        "std": {k: float(np.std([m[k] for m in fold_metrics], ddof=1)) if len(fold_metrics) > 1 else 0.0
                for k in keys},
        "best_epochs": best_epochs,
        "final_epochs": int(np.median(best_epochs)),
        "oof_youden_threshold": youden_threshold(oof.y_true, oof.prob_malign),
        "oof_metrics_at_0.5": compute_metrics(oof.y_true, oof.prob_malign, 0.5),
    }
    suffix = "" if cfg["use_clahe"] else "_clahesiz"
    save_json(summary, out_dir / f"{model_type}{suffix}_cv_ozet.json")
    print(f"\n[{model_type}] ÇAPRAZ DOĞRULAMA ÖZETİ (ortalama ± std):")
    for k in keys:
        print(f"  {k:18s}: {summary['mean'][k]:.4f} ± {summary['std'][k]:.4f}")
    print(f"  en iyi epoch'lar: {best_epochs} -> final eğitim {summary['final_epochs']} epoch", flush=True)
    return summary


# ─────────────────────────────────────
# Son model + test
# ─────────────────────────────────────
def train_final(model_type: str, cfg: Dict, epochs: Optional[int] = None,
                threshold: Optional[float] = None) -> Dict:
    device = get_device()
    splits = load_splits()
    tv = splits[splits.split == "trainval"].reset_index(drop=True)
    te = splits[splits.split == "test"].reset_index(drop=True)
    res_dir = Path(cfg["results_dir"]) / "test"

    cv_file = Path(cfg["results_dir"]) / "capraz_dogrulama" / f"{model_type}_cv_ozet.json"
    cv = json.loads(cv_file.read_text(encoding="utf-8")) if cv_file.exists() else None
    if epochs is None:
        epochs = cv["final_epochs"] if cv else 15
    if threshold is None:
        threshold = cv["oof_youden_threshold"] if cv else 0.5

    print(f"\n=== {model_type} | SON MODEL | {len(tv)} görüntü, {epochs} epoch | {device} ===", flush=True)
    res = train_run(model_type, tv, None, cfg, epochs, f"{model_type}-final", device)
    model = res["model"]

    te_ds = PapSmearDataset.from_frame(te, cfg["image_dir"], get_val_transform(cfg["use_clahe"]))
    y, p = predict_loader(model, make_loader(te_ds, 64, shuffle=False), device)

    m05 = compute_metrics(y, p, 0.5)
    mthr = compute_metrics(y, p, threshold)
    result = {
        "model_type": model_type,
        "epochs": epochs,
        "n_train": int(len(tv)),
        "n_test": int(len(te)),
        "esik_0.5": m05,
        "esik_youden_cv": mthr,
        "youden_threshold_from_cv": threshold,
        "ci95_esik_0.5": bootstrap_ci(y, p, 0.5),
        "alt_sinif_dogrulugu_esik_0.5": per_subclass_accuracy(te["cell_class"], y, p, 0.5),
    }
    save_json(result, res_dir / f"{model_type}_test_sonuclari.json")
    pd.DataFrame({"file": te["file"], "cell_class": te["cell_class"], "y_true": y, "prob_malign": p}) \
        .to_csv(res_dir / f"{model_type}_test_tahminler.csv", index=False)
    plot_confusion_matrix(m05["confusion_matrix"], save_path=str(res_dir / f"{model_type}_karmasiklik_matrisi.png"),
                          title=f"{'EfficientNet-B0' if model_type == 'efficientnet' else 'ResNet50'} — test")
    plot_history(res["history"], str(res_dir / f"{model_type}_final_egitim_egrisi.png"), f"{model_type} — son model")
    print_metrics(m05, f"{model_type} TEST (eşik 0.5)")

    ckpt = Path(cfg["checkpoint_dir"]) / f"{model_type}_best.pth"
    save_checkpoint(
        model, str(ckpt), epoch=epochs, val_acc=(cv["mean"]["accuracy"] if cv else m05["accuracy"]),
        extra={
            "use_clahe": cfg["use_clahe"],
            "image_size": 224,
            "threshold": 0.5,
            "youden_threshold_cv": threshold,
            "cv_mean": cv["mean"] if cv else None,
            "test_metrics": {k: m05[k] for k in ("accuracy", "auc_roc", "f1_malign", "sensitivity", "specificity")},
            "trained_on": "veri setleri/celler_150200 (trainval bölmesi, data/splits.csv)",
        },
        half=(model_type == "resnet50"),   # ResNet50 ~94 MB -> ~47 MB (GitHub sınırı için)
    )
    _empty_cache(device)
    return result


def train(config: Optional[Dict] = None):
    """Eski API ile uyumluluk: verilen model için CV + son model."""
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    mt = cfg.get("model_type", "efficientnet")
    cross_validate(mt, cfg)
    return train_final(mt, cfg)


# ─────────────────────────────────────
# CLI
# ─────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="XAI-GYN eğitim (çapraz doğrulama + test)")
    ap.add_argument("--model", default="all", choices=["efficientnet", "resnet50", "all"])
    ap.add_argument("--mode", default="all", choices=["cv", "final", "all"])
    ap.add_argument("--epochs", type=int, default=DEFAULT_CONFIG["epochs"])
    ap.add_argument("--final_epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--batch_size", type=int, default=DEFAULT_CONFIG["batch_size"])
    ap.add_argument("--folds", type=str, default=None, help="ör. '0,1' (varsayılan: hepsi)")
    ap.add_argument("--no_clahe", action="store_true")
    ap.add_argument("--max_batches", type=int, default=None, help="duman testi için")
    ap.add_argument("--results_dir", type=str, default=DEFAULT_CONFIG["results_dir"])
    args = ap.parse_args()

    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg.update(epochs=args.epochs, batch_size=args.batch_size, use_clahe=not args.no_clahe,
               max_batches=args.max_batches, results_dir=args.results_dir)
    if args.lr is not None:
        cfg["learning_rate"] = args.lr
    folds = [int(x) for x in args.folds.split(",")] if args.folds else None
    models_ = ["efficientnet", "resnet50"] if args.model == "all" else [args.model]

    for mt in models_:
        if args.mode in ("cv", "all"):
            cross_validate(mt, cfg, folds)
        if args.mode in ("final", "all"):
            train_final(mt, cfg, epochs=args.final_epochs)


if __name__ == "__main__":
    main()
