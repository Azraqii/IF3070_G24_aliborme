"""Konfigurasi bersama: seed dan path.

Semua notebook dan script WAJIB panggil `set_seed()` di awal supaya hasil
reproducible (syarat spek: notebook harus menghasilkan nilai yang sama
dengan submisi Kaggle).
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

SEED: int = 42

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "output"
MODEL_DIR = OUTPUT_DIR / "models"
SUBMISSION_DIR = OUTPUT_DIR / "submissions"
FIGURE_DIR = OUTPUT_DIR / "figures"

CLF_DIR = DATA_DIR / "classification"
REG_DIR = DATA_DIR / "regression"

# Ganti kalau nama file / kolom di Kaggle beda.
CLF_TRAIN = CLF_DIR / "train.csv"
CLF_TEST = CLF_DIR / "test.csv"
CLF_SAMPLE_SUB = CLF_DIR / "sample_submission.csv"
REG_TRAIN = REG_DIR / "train.csv"
REG_TEST = REG_DIR / "test.csv"
REG_SAMPLE_SUB = REG_DIR / "sample_submission.csv"

# Diisi setelah D-01 (EDA) ngecek halaman Kaggle.
CLF_TARGET: str | None = None
CLF_ID: str | None = None
REG_TARGET: str | None = None
REG_ID: str | None = None


def set_seed(seed: int = SEED) -> None:
    """Kunci semua sumber randomness yang kita pakai."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def ensure_output_dirs() -> None:
    for d in (MODEL_DIR, SUBMISSION_DIR, FIGURE_DIR):
        d.mkdir(parents=True, exist_ok=True)
