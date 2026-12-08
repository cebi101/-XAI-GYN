"""
XAI-GYN | src/evaluate.py
Değerlendirme: Accuracy, F1, AUC-ROC, karmaşıklık matrisi, duyarlılık/özgüllük,
bootstrap güven aralıkları ve grafikler.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, roc_curve,
)

CLASS_LABELS_TR = ["Benign", "Malign"]


# ─────────────────────────────────────
# Tahmin toplama
# ─────────────────────────────────────
@torch.no_grad()
def predict_loader(model, loader, device: str = "cpu"):
    """Bir DataLoader üzerindeki etiketleri ve malign olasılıklarını döndürür."""
    model.eval()
    ys, ps = [], []
    for images, labels in loader:
        logits = model(images.to(device))
        ps.append(torch.softmax(logits, dim=1)[:, 1].float().cpu().numpy())
        ys.append(np.asarray(labels))
    return np.concatenate(ys).astype(int), np.concatenate(ps).astype(float)


# ─────────────────────────────────────
# Metrikler
# ─────────────────────────────────────
def compute_metrics(y_true: Sequence[int], prob_malign: Sequence[float], threshold: float = 0.5) -> Dict:
    """
    İkili sınıflandırma metrikleri. Pozitif sınıf = malign (1).

    Dönen sözlük JSON'a yazılabilir (yalnızca float/int/list).
    """
    y = np.asarray(y_true).astype(int)
    p = np.asarray(prob_malign).astype(float)
    pred = (p >= threshold).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    has_both = len(np.unique(y)) > 1
    return {
        "n": int(len(y)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)) if has_both else float("nan"),
        "auc_roc": float(roc_auc_score(y, p)) if has_both else float("nan"),
        "f1_malign": float(f1_score(y, pred, pos_label=1, zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "sensitivity": float(recall_score(y, pred, pos_label=1, zero_division=0)),   # malign yakalama
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),         # benign doğru
        "precision_malign": float(precision_score(y, pred, pos_label=1, zero_division=0)),
        "confusion_matrix": cm.tolist(),   # [[TN, FP], [FN, TP]]
    }


def youden_threshold(y_true: Sequence[int], prob_malign: Sequence[float]) -> float:
    """ROC eğrisinde duyarlılık + özgüllük - 1'i en büyükleyen eşik (Youden J)."""
    fpr, tpr, thr = roc_curve(np.asarray(y_true), np.asarray(prob_malign))
    j = tpr - fpr
    t = float(thr[int(np.argmax(j))])
    return float(min(max(t, 1e-6), 1 - 1e-6))


def bootstrap_ci(y_true: Sequence[int], prob_malign: Sequence[float], threshold: float = 0.5,
                 n_boot: int = 1000, seed: int = 42,
                 keys: Iterable[str] = ("accuracy", "auc_roc", "f1_malign", "sensitivity", "specificity")) -> Dict:
    """Bootstrap ile %95 güven aralığı (test seti küçük olduğu için belirsizliği gösterir)."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(prob_malign).astype(float)
    rng = np.random.default_rng(seed)
    keys = list(keys)
    samples = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        m = compute_metrics(y[idx], p[idx], threshold)
        for k in keys:
            samples[k].append(m[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in samples.items()}


def per_subclass_accuracy(cell_classes: Sequence[str], y_true: Sequence[int], prob_malign: Sequence[float],
                          threshold: float = 0.5) -> Dict[str, Dict]:
    """Her hücre alt sınıfı için doğru sınıflandırma oranı (hangi hücre tipi zor?)."""
    cc = np.asarray(cell_classes)
    y = np.asarray(y_true).astype(int)
    pred = (np.asarray(prob_malign) >= threshold).astype(int)
    out = {}
    for c in sorted(set(cc)):
        m = cc == c
        out[c] = {"n": int(m.sum()), "dogru": int((pred[m] == y[m]).sum()),
                  "oran": float((pred[m] == y[m]).mean())}
    return out


def evaluate_model(model, test_loader, device: str = "cpu", threshold: float = 0.5) -> dict:
    """Eski API ile uyumlu: bir loader üzerinde metrikleri hesaplar ve yazdırır."""
    y, p = predict_loader(model, test_loader, device)
    res = compute_metrics(y, p, threshold)
    print_metrics(res)
    return res


def print_metrics(m: Dict, title: str = "MODEL DEĞERLENDİRME SONUÇLARI") -> None:
    print("\n" + "=" * 60 + f"\n  {title}\n" + "=" * 60)
    for k in ("accuracy", "balanced_accuracy", "auc_roc", "f1_malign", "f1_macro", "sensitivity", "specificity"):
        print(f"  {k:18s}: {m[k]:.4f}")
    print(f"  Karmaşıklık matrisi [[TN, FP], [FN, TP]]: {m['confusion_matrix']}")
    print("=" * 60)


def save_json(obj, path: Path | str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# ─────────────────────────────────────
# Grafikler
# ─────────────────────────────────────
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_confusion_matrix(cm: list, class_names: Optional[List[str]] = None,
                          save_path: Optional[str] = None, title: str = "Karmaşıklık Matrisi"):
    """Karmaşıklık matrisini çizer (hücrede adet ve satır yüzdesi)."""
    plt = _plt()
    class_names = class_names or CLASS_LABELS_TR
    cm_arr = np.array(cm)
    row_pct = cm_arr / np.maximum(cm_arr.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    im = ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(xticks=range(len(class_names)), yticks=range(len(class_names)),
           xticklabels=class_names, yticklabels=class_names,
           xlabel="Tahmin", ylabel="Gerçek", title=title)
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            ax.text(j, i, f"{cm_arr[i, j]}\n(%{row_pct[i, j] * 100:.1f})", ha="center", va="center",
                    color="white" if row_pct[i, j] > 0.5 else "black", fontsize=10)
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_roc_curves(curves: Dict[str, tuple], save_path: str, title: str = "ROC Eğrisi (Test Seti)"):
    """curves: {etiket: (y_true, prob_malign)} — birden fazla modeli aynı grafikte gösterir."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for name, (y, p) in curves.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC={roc_auc_score(y, p):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax.set(xlabel="Yanlış pozitif oranı (1 - özgüllük)", ylabel="Doğru pozitif oranı (duyarlılık)",
           title=title, xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_history(history_rows: List[Dict], save_path: str, title: str = ""):
    """Eğitim eğrileri: kayıp ve doğrulama AUC'si."""
    plt = _plt()
    ep = [r["epoch"] for r in history_rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(ep, [r["train_loss"] for r in history_rows], label="eğitim")
    if "val_loss" in history_rows[0]:
        axes[0].plot(ep, [r["val_loss"] for r in history_rows], label="doğrulama")
    axes[0].set(title="Kayıp (loss)", xlabel="epoch")
    axes[0].legend()
    if "val_auc" in history_rows[0]:
        axes[1].plot(ep, [r["val_auc"] for r in history_rows], label="doğrulama AUC")
        axes[1].plot(ep, [r["val_bal_acc"] for r in history_rows], label="doğrulama dengeli doğruluk")
    axes[1].plot(ep, [r["train_acc"] for r in history_rows], label="eğitim doğruluk")
    axes[1].set(title="Başarım", xlabel="epoch", ylim=(0.4, 1.01))
    axes[1].legend()
    for a in axes:
        a.grid(alpha=0.3)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    print("Evaluate modülü yüklendi ✓")
