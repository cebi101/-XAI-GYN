"""
XAI-GYN | src/rapor.py
Eğitim, test, segmentasyon ve XAI sonuçlarını tek bir özet dosyasına toplar:
    sonuclar/OZET.md, sonuclar/ozet.json ve karşılaştırma grafikleri.

Ek analizler:
  • Model karşılaştırması (test seti): McNemar testi ve AUC farkı için bootstrap %95 güven aralığı.
  • Kırpma boyutu kısayolu: Veri setinde anormal hücreler daha küçük karelere kırpılmış.
    Benign ve malign görüntülerin benzer boyutta olduğu alt kümede, "yalnızca boyut" ile
    modelin ayırma gücü karşılaştırılır.

Kullanım:  python -m src.rapor
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.dataset import CELL_CLASSES, DEFAULT_IMAGE_DIR, load_splits  # noqa: E402
from src.evaluate import plot_roc_curves, save_json  # noqa: E402

RES = ROOT / "sonuclar"
NAMES = {"efficientnet": "EfficientNet-B0", "resnet50": "ResNet50"}
KEYS = [("accuracy", "Doğruluk"), ("balanced_accuracy", "Dengeli doğruluk"), ("auc_roc", "AUC-ROC"),
        ("f1_malign", "F1 (malign)"), ("sensitivity", "Duyarlılık"), ("specificity", "Özgüllük")]


def _load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def model_comparison(preds: dict, n_boot: int = 2000, seed: int = 42) -> dict:
    """İki modelin aynı test görüntülerindeki tahminlerini karşılaştırır."""
    a, b = preds["efficientnet"], preds["resnet50"]
    m = a.merge(b, on=["file", "y_true"], suffixes=("_e", "_r"))
    y = m.y_true.values
    ce = (m.prob_malign_e.values >= 0.5) == y
    cr = (m.prob_malign_r.values >= 0.5) == y
    n01, n10 = int((ce & ~cr).sum()), int((~ce & cr).sum())     # yalnız biri doğru
    p_mcnemar = float(binomtest(n01, n01 + n10, 0.5).pvalue) if n01 + n10 > 0 else 1.0
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        diffs.append(roc_auc_score(y[i], m.prob_malign_e.values[i]) - roc_auc_score(y[i], m.prob_malign_r.values[i]))
    return {
        "n": int(len(y)),
        "yalniz_efficientnet_dogru": n01, "yalniz_resnet50_dogru": n10,
        "mcnemar_p": p_mcnemar,
        "auc_farki_efficientnet_eksi_resnet50": float(roc_auc_score(y, m.prob_malign_e) - roc_auc_score(y, m.prob_malign_r)),
        "auc_farki_ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
    }


def _size(path: Path):
    with Image.open(path) as im:
        return im.size


def size_shortcut(preds: dict) -> dict:
    """Kırpma boyutu kısayolu analizi (test seti)."""
    sp = load_splits()
    sp["alan"] = [float(np.prod(_size(DEFAULT_IMAGE_DIR / f))) for f in sp.file]
    kenar = np.sqrt(sp.alan)
    te = sp[sp.split == "test"].copy()
    out = {"ortanca_kenar_px": {k: float(v) for k, v in kenar.groupby(sp.label).median().items()},
           "ortanca_kenar_px_alt_sinif": {k: float(v) for k, v in kenar.groupby(sp.cell_class).median().items()},
           "tum_test": {"n": int(len(te)), "yalniz_boyut_auc": float(roc_auc_score(te.label_idx, -te.alan))}}
    ab, am = te[te.label_idx == 0].alan, te[te.label_idx == 1].alan
    lo, hi = max(ab.quantile(0.1), am.quantile(0.1)), min(ab.quantile(0.9), am.quantile(0.9))
    sub = te[(te.alan >= lo) & (te.alan <= hi)]
    res = {"alan_araligi_px": [float(lo), float(hi)], "n": int(len(sub)),
           "benign": int((sub.label_idx == 0).sum()), "malign": int((sub.label_idx == 1).sum())}
    if sub.label_idx.nunique() == 2:
        res["yalniz_boyut_auc"] = float(roc_auc_score(sub.label_idx, -sub.alan))
        for mt, p in preds.items():
            s = sub.merge(p[["file", "prob_malign"]], on="file")
            res[f"{mt}_auc"] = float(roc_auc_score(s.label_idx, s.prob_malign))
            res[f"{mt}_dogruluk"] = float(((s.prob_malign >= 0.5) == s.label_idx).mean())
    for mt, p in preds.items():
        out["tum_test"][f"{mt}_auc"] = float(roc_auc_score(p.y_true, p.prob_malign))
    out["benzer_boyutlu_alt_kume"] = res
    return out


def _fmt(v, pct=False):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    return f"%{v * 100:.1f}" if pct else f"{v:.3f}"


def plot_cv_bars(cvs: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = [k for k, _ in KEYS]
    x = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for i, (mt, cv) in enumerate(cvs.items()):
        ax.bar(x + (i - 0.5) * 0.38, [cv["mean"][k] for k in keys], 0.38, yerr=[cv["std"][k] for k in keys],
               capsize=3, label=NAMES[mt])
    ax.set_xticks(x, [t for _, t in KEYS])
    ax.set_ylim(min(0.8, min(cv["mean"][k] for cv in cvs.values() for k in keys) - 0.05), 1.005)
    ax.set_title("5 katlı çapraz doğrulama (ortalama ± std)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=len(cvs), frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main():
    sp = load_splits()
    cvs = {m: _load(RES / "capraz_dogrulama" / f"{m}_cv_ozet.json") for m in NAMES}
    tests = {m: _load(RES / "test" / f"{m}_test_sonuclari.json") for m in NAMES}
    preds = {m: pd.read_csv(RES / "test" / f"{m}_test_tahminler.csv") for m in NAMES
             if (RES / "test" / f"{m}_test_tahminler.csv").exists()}
    cvs = {k: v for k, v in cvs.items() if v}
    tests = {k: v for k, v in tests.items() if v}
    unet = _load(RES / "segmentasyon" / "unet_sonuclari.json")
    xai = _load(RES / "xai" / "efficientnet_xai_karsilastirma.json")

    ozet = {"veri": {
        "toplam": int(len(sp)),
        "sinif": sp.groupby("label").size().to_dict(),
        "bolme": sp.groupby(["split", "label"]).size().unstack(fill_value=0).to_dict(orient="index"),
    }}
    L = ["# XAI-GYN — Sonuç Özeti", "",
         "_Bu dosya `python -m src.rapor` ile otomatik üretilir._", "",
         "## Veri", "",
         f"- Toplam {len(sp)} hücre görüntüsü, 13 hücre sınıfı: "
         f"{(sp.label == 'benign').sum()} benign (normal), {(sp.label == 'malign').sum()} malign (displazi + karsinom).",
         f"- Test seti: {(sp.split == 'test').sum()} görüntü (benign {((sp.split == 'test') & (sp.label == 'benign')).sum()}, "
         f"malign {((sp.split == 'test') & (sp.label == 'malign')).sum()}); kalan "
         f"{(sp.split == 'trainval').sum()} görüntü 5 kata bölündü. Aynı lamın hücreleri aynı tarafta.", ""]

    if cvs:
        L += ["## 5 katlı çapraz doğrulama (ortalama ± std)", "",
              "| Model | " + " | ".join(t for _, t in KEYS) + " | En iyi epoch'lar |",
              "|---|" + "---|" * (len(KEYS) + 1)]
        for m, cv in cvs.items():
            L.append(f"| {NAMES[m]} | " + " | ".join(f"{cv['mean'][k]:.3f} ± {cv['std'][k]:.3f}" for k, _ in KEYS)
                     + f" | {cv['best_epochs']} |")
        L.append("")
        plot_cv_bars(cvs, RES / "capraz_dogrulama" / "cv_karsilastirma.png")
        ozet["capraz_dogrulama"] = {m: {"mean": cv["mean"], "std": cv["std"]} for m, cv in cvs.items()}

    if tests:
        L += ["## Ayrı test seti (eşik 0.5)", "",
              "| Model | " + " | ".join(t for _, t in KEYS) + " | Karmaşıklık matrisi [[TN, FP], [FN, TP]] |",
              "|---|" + "---|" * (len(KEYS) + 1)]
        for m, t in tests.items():
            e = t["esik_0.5"]
            L.append(f"| {NAMES[m]} | " + " | ".join(_fmt(e[k]) for k, _ in KEYS) + f" | {e['confusion_matrix']} |")
        L += ["", "%95 güven aralıkları (bootstrap, 1000 tekrar):", ""]
        for m, t in tests.items():
            ci = t["ci95_esik_0.5"]
            L.append(f"- **{NAMES[m]}**: " + ", ".join(f"{k} [{v[0]:.3f}, {v[1]:.3f}]" for k, v in ci.items()))
        L += ["", "Youden eşiği (yalnızca çapraz doğrulama tahminlerinden seçildi) ile test:", ""]
        for m, t in tests.items():
            e = t["esik_youden_cv"]
            L.append(f"- **{NAMES[m]}** (eşik {t['youden_threshold_from_cv']:.3f}): doğruluk {e['accuracy']:.3f}, "
                     f"duyarlılık {e['sensitivity']:.3f}, özgüllük {e['specificity']:.3f}")
        L += ["", "### Hücre alt sınıfına göre test doğruluğu", "",
              "| Alt sınıf | Açıklama | Etiket | n | " + " | ".join(NAMES[m] for m in tests) + " |",
              "|---|---|---|---|" + "---|" * len(tests)]
        first = next(iter(tests.values()))["alt_sinif_dogrulugu_esik_0.5"]
        for code in first:
            cc = CELL_CLASSES[code]
            L.append(f"| {code} | {cc.name_tr} | {cc.label} | {first[code]['n']} | " +
                     " | ".join(f"{t['alt_sinif_dogrulugu_esik_0.5'][code]['dogru']}/{t['alt_sinif_dogrulugu_esik_0.5'][code]['n']}"
                                for t in tests.values()) + " |")
        L.append("")
        ozet["test"] = {m: {"esik_0.5": {k: t["esik_0.5"][k] for k, _ in KEYS},
                            "ci95": t["ci95_esik_0.5"]} for m, t in tests.items()}
        plot_roc_curves({NAMES[m]: (p.y_true.values, p.prob_malign.values) for m, p in preds.items()},
                        str(RES / "test" / "roc_karsilastirma.png"))

    if len(preds) == 2:
        mc = model_comparison(preds)
        ozet["model_karsilastirma"] = mc
        L += ["## EfficientNet-B0 ve ResNet50 farkı anlamlı mı? (test seti)", "",
              f"- Yalnız EfficientNet'in doğru bildiği görüntü: {mc['yalniz_efficientnet_dogru']}, "
              f"yalnız ResNet50'nin: {mc['yalniz_resnet50_dogru']} → McNemar p = {mc['mcnemar_p']:.3f}",
              f"- AUC farkı (EfficientNet − ResNet50): {mc['auc_farki_efficientnet_eksi_resnet50']:+.4f}, "
              f"%95 GA [{mc['auc_farki_ci95'][0]:+.4f}, {mc['auc_farki_ci95'][1]:+.4f}]",
              "- p ≥ 0.05 ve güven aralığı 0'ı içeriyorsa fark bu test setiyle istatistiksel olarak ayırt edilemez.", ""]

    if preds:
        sz = size_shortcut(preds)
        ozet["kirpma_boyutu_analizi"] = sz
        s = sz["benzer_boyutlu_alt_kume"]
        L += ["## Kırpma boyutu kısayolu analizi", "",
              f"Veri setinde anormal hücreler daha küçük karelere kırpılmış: ortanca kenar uzunluğu (√alan) benign "
              f"{sz['ortanca_kenar_px']['benign']:.0f} px, malign {sz['ortanca_kenar_px']['malign']:.0f} px "
              f"(en küçük CIS {sz['ortanca_kenar_px_alt_sinif']['CIS']:.0f} px, en büyük INTER "
              f"{sz['ortanca_kenar_px_alt_sinif']['INTER']:.0f} px). "
              "Bu yüzden yalnızca görüntü boyutuna bakan bir kural da benign/malign ayırabilir.", "",
              f"- Tüm test setinde yalnızca boyut AUC: {sz['tum_test']['yalniz_boyut_auc']:.3f}"]
        for m in preds:
            L.append(f"- Tüm test setinde {NAMES[m]} AUC: {sz['tum_test'][f'{m}_auc']:.3f}")
        if "yalniz_boyut_auc" in s:
            L += [f"- Benign ve malign görüntülerin benzer boyutlu olduğu alt küme "
                  f"({s['alan_araligi_px'][0]:.0f}–{s['alan_araligi_px'][1]:.0f} piksel alan; n={s['n']}, "
                  f"benign {s['benign']}, malign {s['malign']}): yalnızca boyut AUC {s['yalniz_boyut_auc']:.3f}"]
            for m in preds:
                L.append(f"  - {NAMES[m]}: AUC {s[f'{m}_auc']:.3f}, doğruluk {s[f'{m}_dogruluk']:.3f}")
        L.append("")

    if unet:
        L += ["## U-Net segmentasyonu", "",
              f"- Test Dice (otomatik maskelere göre): çekirdek {unet['test_dice']['cekirdek']:.3f}, "
              f"hücre {unet['test_dice']['hucre']:.3f}",
              f"- U-Net'ten ölçülen N/C oranı ile benign/malign ayırma: AUC {unet['test_nc_orani_auc_unet']:.3f} "
              f"(ortanca N/C: benign {unet['test_nc_orani_ortanca']['benign']:.2f}, malign {unet['test_nc_orani_ortanca']['malign']:.2f})",
              "- Not: Uzman çizimi maske yok; maskeler klasik görüntü işlemeyle otomatik üretildi.", ""]
        ozet["unet"] = unet

    if xai:
        L += [(RES / "xai" / "efficientnet_xai_karsilastirma.md").read_text(encoding="utf-8").replace("# XAI", "## XAI"), ""]
        ozet["xai"] = xai

    (RES / "OZET.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    save_json(ozet, RES / "ozet.json")
    print("\n".join(L))


if __name__ == "__main__":
    main()
