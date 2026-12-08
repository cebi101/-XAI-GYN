"""
XAI-GYN | src/dataset.py
Pap smear hücre veri seti: etiketleme, lam (slayt) gruplu bölme ve PyTorch Dataset.

Etiket kuralı (taahhüt belgesi, madde 3):
    Hücre sınıfı dosya adının başındaki koddan okunur ve
    normal -> benign, displazi / karsinom -> malign olarak eşlenir.

Not: `veri setleri/celler_150200-1.txt` içindeki TRUE/FALSE sütunu benign/malign
bilgisi DEĞİLDİR (ör. normal CYL/SUPER hücrelerinin hepsi TRUE). Bu yüzden
etiket o sütundan alınmaz.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

# ─────────────────────────────────────
# Sınıf tanımları
# ─────────────────────────────────────
CLASS_NAMES = ["benign", "malign"]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {idx: name for name, idx in CLASS_TO_IDX.items()}

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_IMAGE_DIR = ROOT / "veri setleri" / "celler_150200"
DEFAULT_SPLIT_FILE = ROOT / "data" / "splits.csv"
SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class CellClass:
    code: str        # dosya adındaki kod
    name_tr: str     # Türkçe ad
    category: str    # normal | displazi | karsinom
    label: str       # benign | malign


# Dosya adı kodu -> hücre sınıfı
CELL_CLASSES: Dict[str, CellClass] = {c.code: c for c in [
    # Normal hücreler -> benign
    CellClass("SUPER",    "Yüzeyel skuamöz hücre",           "normal",   "benign"),
    CellClass("INTER",    "Ara (intermediate) skuamöz hücre", "normal",   "benign"),
    CellClass("PARA",     "Parabazal hücre",                 "normal",   "benign"),
    CellClass("CYL",      "Silindirik (kolumnar) hücre",     "normal",   "benign"),
    CellClass("META_",    "Metaplastik hücre",               "normal",   "benign"),
    # Displaziler -> malign (anormal)
    CellClass("LET",      "Hafif displazi",                  "displazi", "malign"),
    CellClass("MOD",      "Orta displazi",                   "displazi", "malign"),
    CellClass("SVAR",     "Ağır displazi",                   "displazi", "malign"),
    CellClass("DM_LET",   "Hafif displazi (metaplastik)",    "displazi", "malign"),
    CellClass("DM_MOD",   "Orta displazi (metaplastik)",     "displazi", "malign"),
    CellClass("DM_SVAER", "Ağır displazi (metaplastik)",     "displazi", "malign"),
    # Karsinomlar -> malign
    CellClass("CIS",      "Karsinoma in situ (skuamöz)",     "karsinom", "malign"),
    CellClass("AIS",      "Adenokarsinoma in situ",          "karsinom", "malign"),
]}

_NAME_RE = re.compile(r"^(?P<code>[A-Z_]+?)(?P<num>\d+)$")


def parse_filename(stem: str) -> Tuple[str, str]:
    """
    Dosya adından (uzantısız) hücre sınıfı kodunu ve lam (slayt) kimliğini çıkarır.

    Örnek: "AIS11003" -> ("AIS", "AIS11")   (lam 11'in 3. hücresi)
           "DM_SVAER01001" -> ("DM_SVAER", "DM_SVAER01")

    Aynı lamdan gelen hücreler eğitim ve test arasında bölünmemelidir; aksi hâlde
    test sonucu olduğundan iyi görünür (veri sızıntısı).
    """
    m = _NAME_RE.match(stem)
    if not m:
        raise ValueError(f"Beklenmeyen dosya adı: {stem!r}")
    code, num = m.group("code"), m.group("num")
    if code not in CELL_CLASSES:
        raise ValueError(f"Bilinmeyen hücre sınıfı kodu: {code!r} ({stem})")
    slide = num[:-3] if len(num) > 3 else num
    return code, f"{code}{slide}"


def build_manifest(image_dir: Path | str = DEFAULT_IMAGE_DIR) -> pd.DataFrame:
    """
    Görüntü klasörünü tarar ve her görüntü için bir satır üretir.

    Sütunlar: file, cell_class, category, label, label_idx, group
    """
    image_dir = Path(image_dir)
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Görüntü klasörü bulunamadı: {image_dir}")

    rows = []
    for p in sorted(image_dir.iterdir()):
        if p.suffix.lower() not in SUPPORTED_EXT:
            continue
        code, group = parse_filename(p.stem)
        cc = CELL_CLASSES[code]
        rows.append({
            "file": p.name,
            "cell_class": code,
            "category": cc.category,
            "label": cc.label,
            "label_idx": CLASS_TO_IDX[cc.label],
            "group": group,
        })
    if not rows:
        raise ValueError(f"Klasörde görüntü yok: {image_dir}")
    return pd.DataFrame(rows)


def make_splits(
    manifest: pd.DataFrame,
    n_folds: int = 5,
    test_fraction_folds: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Lam gruplarını bölmeden, hücre sınıfı oranlarını koruyarak:
      1) ~%20'lik ayrı bir TEST seti ayırır (hiç eğitimde/seçimde kullanılmaz),
      2) kalan ~%80'i `n_folds` katlı çapraz doğrulama katlarına böler.

    Dönen tabloya `split` ("test" | "trainval") ve `fold` (0..n_folds-1, test için -1)
    sütunları eklenir.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    df = manifest.copy().reset_index(drop=True)
    y = df["cell_class"].values          # alt sınıfa göre katmanla -> etiket oranı da korunur
    groups = df["group"].values

    outer = StratifiedGroupKFold(n_splits=test_fraction_folds, shuffle=True, random_state=seed)
    trainval_idx, test_idx = next(outer.split(df, y, groups))

    df["split"] = "trainval"
    df.loc[test_idx, "split"] = "test"
    df["fold"] = -1

    tv = df.loc[trainval_idx]
    inner = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, val_rel) in enumerate(inner.split(tv, tv["cell_class"].values, tv["group"].values)):
        df.loc[tv.index[val_rel], "fold"] = k

    _check_no_group_leak(df)
    return df


def _check_no_group_leak(df: pd.DataFrame) -> None:
    """Aynı lam hem test hem eğitimde, ya da iki farklı katta olmamalı."""
    test_groups = set(df.loc[df.split == "test", "group"])
    tv_groups = set(df.loc[df.split == "trainval", "group"])
    leak = test_groups & tv_groups
    if leak:
        raise AssertionError(f"Lam sızıntısı (test/eğitim): {sorted(leak)[:5]}")
    per_group_folds = df[df.split == "trainval"].groupby("group")["fold"].nunique()
    if (per_group_folds > 1).any():
        raise AssertionError("Bir lam birden fazla kata düşmüş.")


def load_splits(split_file: Path | str = DEFAULT_SPLIT_FILE,
                image_dir: Path | str = DEFAULT_IMAGE_DIR,
                create_if_missing: bool = True) -> pd.DataFrame:
    """Kayıtlı bölmeyi okur; yoksa üretip kaydeder (tekrarlanabilirlik için)."""
    split_file = Path(split_file)
    if split_file.exists():
        return pd.read_csv(split_file)
    if not create_if_missing:
        raise FileNotFoundError(split_file)
    df = make_splits(build_manifest(image_dir))
    split_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(split_file, index=False)
    return df


# ─────────────────────────────────────
# PyTorch Dataset
# ─────────────────────────────────────
class PapSmearDataset(Dataset):
    """
    Pap smear hücre görüntüleri için Dataset.

    Görüntüler küçük olduğundan (ortanca ~130 px) ilk erişimde RAM'e alınır;
    sonraki epoch'lar diskten okumaz.

    Args:
        files     : Görüntü dosya yolları
        labels    : 0 (benign) / 1 (malign)
        transform : Albumentations dönüşümü (image=np.ndarray -> {"image": Tensor})
        cache     : Görüntüleri bellekte tut
    """

    def __init__(self, files: Sequence[Path | str], labels: Sequence[int],
                 transform: Optional[Callable] = None, cache: bool = True):
        if len(files) != len(labels):
            raise ValueError("files ve labels uzunlukları eşit olmalı")
        self.files = [Path(f) for f in files]
        self.labels = [int(l) for l in labels]
        self.transform = transform
        self.cache = cache
        self._cache: Dict[int, np.ndarray] = {}

    @classmethod
    def from_frame(cls, df: pd.DataFrame, image_dir: Path | str = DEFAULT_IMAGE_DIR,
                   transform: Optional[Callable] = None, cache: bool = True) -> "PapSmearDataset":
        image_dir = Path(image_dir)
        return cls([image_dir / f for f in df["file"]], df["label_idx"].tolist(), transform, cache)

    def __len__(self) -> int:
        return len(self.files)

    def load_rgb(self, idx: int) -> np.ndarray:
        if self.cache and idx in self._cache:
            return self._cache[idx]
        img = np.array(Image.open(self.files[idx]).convert("RGB"))
        if self.cache:
            self._cache[idx] = img
        return img

    def __getitem__(self, idx: int):
        img = self.load_rgb(idx)
        if self.transform is not None:
            tensor = self.transform(image=img)["image"]
        else:
            tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        return tensor, self.labels[idx]

    def class_weights(self) -> torch.Tensor:
        """Sınıf dengesizliği için ağırlık: toplam / (sınıf_sayısı * sınıf_adedi)."""
        counts = np.bincount(self.labels, minlength=len(CLASS_NAMES)).astype(float)
        counts[counts == 0] = 1.0
        return torch.tensor(len(self.labels) / (len(CLASS_NAMES) * counts), dtype=torch.float)


# Eski adla uyumluluk (eski kod/notlar ColposcopyDataset diyordu)
ColposcopyDataset = PapSmearDataset


def make_loader(ds: Dataset, batch_size: int, shuffle: bool, seed: int = 42) -> DataLoader:
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0, generator=g)


if __name__ == "__main__":
    df = load_splits()
    print(df.groupby(["split", "label"]).size().unstack(fill_value=0))
    print(df[df.split == "trainval"].groupby(["fold", "label"]).size().unstack(fill_value=0))
