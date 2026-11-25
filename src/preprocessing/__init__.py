"""Preprocessing (PIC: Orang 1, task D-02 s.d. D-06).

Semua transformer punya `fit(X, y=None)`, `transform(X)`, `fit_transform(X, y=None)`,
menerima dan mengembalikan pandas DataFrame, dan statistiknya HANYA dihitung
dari data train. Pipeline bisa langsung dipasang ke
`src.evaluation.validation.cross_validate(preprocessor=...)`.

Contoh:
    from src.preprocessing import build_classification_pipeline, load_classification

    X_train, y_train, X_test, test_ids = load_classification()
    prep = build_classification_pipeline()
    Xtr = prep.fit_transform(X_train, y_train)   # fit hanya di train
    Xte = prep.transform(X_test)                 # test cuma di-transform
    prep.steps                                   # daftar langkah yang sudah di-fit
"""
from __future__ import annotations

import pandas as pd

from src import config
from src.preprocessing.classification import build_classification_pipeline
from src.preprocessing.regression import build_regression_pipeline

__all__ = [
    "build_classification_pipeline",
    "build_regression_pipeline",
    "load_classification",
    "load_regression",
]


def _load(train_path, test_path, target: str, id_col: str):
    # id dibaca sebagai string (nilainya mirip angka dan harus identik di submission)
    train = pd.read_csv(train_path, dtype={id_col: str})
    test = pd.read_csv(test_path, dtype={id_col: str})
    y_train = train[target].copy()
    X_train = train.drop(columns=[id_col, target])
    X_test = test.drop(columns=[id_col])
    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("Kolom fitur train dan test tidak sama")
    return X_train, y_train, X_test, test[id_col].copy()


def load_classification():
    """Return (X_train, y_train, X_test, test_ids); path dari src/config.py."""
    return _load(config.CLF_TRAIN, config.CLF_TEST, config.CLF_TARGET, config.CLF_ID)


def load_regression():
    """Return (X_train, y_train, X_test, test_ids); path dari src/config.py."""
    return _load(config.REG_TRAIN, config.REG_TEST, config.REG_TARGET, config.REG_ID)
