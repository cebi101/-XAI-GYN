"""
XAI-GYN | prepare_dataset.py
Veri setini etiketler ve tekrarlanabilir eğitim/test bölmesini `data/splits.csv` dosyasına yazar.

Etiket: dosya adındaki hücre sınıfından (normal -> benign, displazi/karsinom -> malign).
Bölme : aynı lamdan (slayttan) gelen hücreler aynı tarafta kalır; ~%20 test + 5 kat.

Kullanım:
    python prepare_dataset.py                 # data/splits.csv üretir ve özet yazar
    python prepare_dataset.py --export        # ayrıca data/processed/{benign,malign}/ klasörlerine kopyalar
"""

import argparse
import shutil
from pathlib import Path

from src.dataset import DEFAULT_IMAGE_DIR, DEFAULT_SPLIT_FILE, build_manifest, make_splits

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image_dir", default=str(DEFAULT_IMAGE_DIR))
    ap.add_argument("--out", default=str(DEFAULT_SPLIT_FILE))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--export", action="store_true", help="data/processed/{benign,malign} klasörlerine kopyala")
    args = ap.parse_args()

    df = make_splits(build_manifest(args.image_dir), seed=args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Bölme kaydedildi: {args.out}  ({len(df)} görüntü)\n")
    print(df.groupby(["cell_class", "label"]).size().rename("adet").to_string(), "\n")
    print(df.groupby(["split", "label"]).size().unstack(fill_value=0).to_string())

    if args.export:
        out = ROOT / "data" / "processed"
        for _, r in df.iterrows():
            dst = out / r.label / r.file
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(Path(args.image_dir) / r.file, dst)
        print(f"\nKopyalandı: {out}/benign, {out}/malign")


if __name__ == "__main__":
    main()
