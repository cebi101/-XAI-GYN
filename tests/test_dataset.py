"""
XAI-GYN | tests/test_dataset.py
Etiketleme ve veri bölme testleri. Bu testler, eski sürümdeki iki hatanın
(TRUE/FALSE sütunundan yanlış etiket, eksik DM_SVAER görüntüleri) geri gelmesini önler.
"""

import numpy as np
import pandas as pd
import pytest

from src.dataset import (
    CELL_CLASSES, DEFAULT_IMAGE_DIR, PapSmearDataset, build_manifest, make_splits, parse_filename,
)

needs_data = pytest.mark.skipif(not DEFAULT_IMAGE_DIR.is_dir(), reason="veri seti klasörü yok")


class TestParseFilename:
    @pytest.mark.parametrize("stem, code, group", [
        ("AIS11003", "AIS", "AIS11"),
        ("CIS01005", "CIS", "CIS01"),
        ("DM_SVAER01001", "DM_SVAER", "DM_SVAER01"),
        ("META_52002", "META_", "META_52"),
        ("SVAR100001", "SVAR", "SVAR100"),
    ])
    def test_code_and_slide(self, stem, code, group):
        assert parse_filename(stem) == (code, group)

    def test_unknown_code_raises(self):
        with pytest.raises(ValueError):
            parse_filename("XYZ01001")

    def test_bad_name_raises(self):
        with pytest.raises(ValueError):
            parse_filename("resim")


class TestLabelMapping:
    def test_normal_cells_are_benign(self):
        for code in ("SUPER", "INTER", "PARA", "CYL", "META_"):
            assert CELL_CLASSES[code].label == "benign"
            assert CELL_CLASSES[code].category == "normal"

    def test_dysplasia_and_carcinoma_are_malign(self):
        for code in ("LET", "MOD", "SVAR", "DM_LET", "DM_MOD", "DM_SVAER", "CIS", "AIS"):
            assert CELL_CLASSES[code].label == "malign"
        assert CELL_CLASSES["CIS"].category == "karsinom"
        assert CELL_CLASSES["LET"].category == "displazi"


@needs_data
class TestManifest:
    def test_all_images_labelled(self):
        df = build_manifest()
        assert len(df) == 1061                      # eski sürüm 47 DM_SVAER görüntüsünü kaçırıyordu
        assert (df.cell_class == "DM_SVAER").sum() == 47
        assert (df.label == "benign").sum() == 256
        assert (df.label == "malign").sum() == 805

    def test_columnar_cells_not_malign(self):
        """Eski hata: txt'deki TRUE sütunu yüzünden tüm CYL hücreleri malign etiketleniyordu."""
        df = build_manifest()
        assert set(df[df.cell_class == "CYL"].label) == {"benign"}


@needs_data
class TestSplits:
    @pytest.fixture(scope="class")
    def splits(self):
        return make_splits(build_manifest(), n_folds=5, seed=42)

    def test_test_fraction(self, splits):
        frac = (splits.split == "test").mean()
        assert 0.15 < frac < 0.25

    def test_no_slide_in_both_test_and_train(self, splits):
        test_g = set(splits[splits.split == "test"].group)
        tv_g = set(splits[splits.split == "trainval"].group)
        assert not (test_g & tv_g)

    def test_each_slide_single_fold(self, splits):
        tv = splits[splits.split == "trainval"]
        assert tv.groupby("group").fold.nunique().max() == 1
        assert sorted(tv.fold.unique()) == [0, 1, 2, 3, 4]

    def test_label_ratio_preserved(self, splits):
        overall = (splits.label == "malign").mean()
        for _, g in splits[splits.split == "trainval"].groupby("fold"):
            assert abs((g.label == "malign").mean() - overall) < 0.08

    def test_deterministic(self, splits):
        again = make_splits(build_manifest(), n_folds=5, seed=42)
        pd.testing.assert_frame_equal(splits, again)


def test_dataset_class_weights_balance(tmp_path):
    from PIL import Image
    files = []
    for i in range(4):
        f = tmp_path / f"img{i}.png"
        Image.fromarray(np.full((10, 12, 3), 40 * i, np.uint8)).save(f)
        files.append(f)
    ds = PapSmearDataset(files, [0, 1, 1, 1])
    w = ds.class_weights()
    assert w[0] > w[1]                                # az olan sınıf daha ağır
    x, y = ds[0]
    assert x.shape == (3, 10, 12) and y == 0
