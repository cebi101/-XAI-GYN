"""Ortak test ayarları: testler her makinede aynı sonucu versin diye CPU'da çalışır."""
import os
import sys
from pathlib import Path

os.environ.setdefault("XAI_GYN_DEVICE", "cpu")
os.environ.setdefault("XAI_GYN_LIME_SAMPLES", "40")
os.environ.setdefault("XAI_GYN_SHAP_SAMPLES", "4")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
