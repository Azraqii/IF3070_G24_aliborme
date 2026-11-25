"""Ablation keputusan preprocessing (Langkah 4 / D-06).

Tiap konfigurasi dievaluasi dengan CV 5-fold lewat `src.evaluation.cross_validate`
memakai model sklearn SEMENTARA sebagai alat ukur (LogisticRegression untuk
klasifikasi, LinearRegression untuk regresi). Pipeline di-fit ulang di tiap
fold (hanya dari train fold), jadi hasilnya bebas leakage.

Tabel hasil:
  * baseline            : hanya imputasi + scaling
  * "+ <langkah>"       : baseline + satu langkah (efek marginal)
  * final               : konfigurasi default pipeline
  * "final - <langkah>" : final dengan satu langkah dimatikan (leave-one-out)
  * "final + <langkah>" : final ditambah satu langkah yang default-nya off
"""
from __future__ import annotations

import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression

from src.config import SEED
from src.evaluation import (
    CLASSIFICATION_METRICS,
    REGRESSION_METRICS,
    KFold,
    StratifiedKFold,
    cross_validate,
)
from src.preprocessing.classification import build_classification_pipeline
from src.preprocessing.regression import build_regression_pipeline

# --------------------------------------------------------------------- #
# Klasifikasi
# --------------------------------------------------------------------- #
CLF_BASE = dict(sentinel=False, fix_values=False, log1p=False, winsorize=False, select=False)
CLF_STEPS: dict[str, dict] = {
    "sentinel -> NaN (tanpa flag)": dict(sentinel=True, sentinel_flag=False),
    "sentinel -> NaN + flag": dict(sentinel=True, sentinel_flag=True),
    "clip rasio redirect": dict(fix_values=True, binarize_report=False),
    "clip redirect + laporan_statistik biner": dict(fix_values=True, binarize_report=True),
    "log1p fitur skewed": dict(log1p=True),
    "winsorize 1%-99%": dict(winsorize=True),
    "log1p + winsorize": dict(log1p=True, winsorize=True),
    "flag missing": dict(missing_flags=True),
    "seleksi fitur (var + |r|>0.90)": dict(select=True, corr_threshold=0.90),
    "seleksi fitur (var + |r|>0.95)": dict(select=True),
    "seleksi fitur (var + |r|>0.98)": dict(select=True, corr_threshold=0.98),
    "seleksi fitur + MI top-40": dict(select=True, mi_top_k=40),
    "PCA 95% variance": dict(pca_components=0.95),
    "PCA 99% variance": dict(pca_components=0.99),
}
# Langkah yang di-matikan satu per satu dari konfigurasi final.
CLF_LOO: dict[str, dict] = {
    "sentinel flag": dict(sentinel_flag=False),
    "sentinel -> NaN": dict(sentinel=False),
    "fix_values (clip + biner)": dict(fix_values=False),
    "laporan_statistik biner": dict(binarize_report=False),
    "log1p": dict(log1p=False),
    "winsorize": dict(winsorize=False),
    "seleksi fitur": dict(select=False),
}
CLF_EXTRA: dict[str, dict] = {
    "sentinel flag": dict(sentinel_flag=True),
    "flag missing": dict(missing_flags=True),
    "PCA 99% variance": dict(pca_components=0.99),
    "MI top-40": dict(mi_top_k=40),
}

# --------------------------------------------------------------------- #
# Regresi
# --------------------------------------------------------------------- #
REG_BASE = dict(fix_level=False, split_categories=False, infer_kiper=False, missing_flags=False,
                group_impute=False, log1p=False, select=False)
REG_STEPS: dict[str, dict] = {
    "round level_liga": dict(fix_level=True),
    "kelompok_posisi + tipe_badan_dasar (tanpa detail posisi)": dict(split_categories=True),
    "kelompok + tipe_badan_dasar + posisi_utama detail": dict(split_categories=True, keep_posisi_detail=True),
    "median per kelompok_posisi": dict(split_categories=True, group_impute=True),
    "median per kelompok + infer kiper": dict(split_categories=True, group_impute=True, infer_kiper=True),
    "log1p kolom uang": dict(log1p=True),
    "kiper_rata": dict(kiper_mean=True),
    "bmi": dict(bmi=True),
    "flag missing": dict(missing_flags=True),
    "log1p uang + flag missing": dict(log1p=True, missing_flags=True),
    "seleksi fitur (var + |r|>0.95)": dict(select=True),
    "seleksi fitur (var + |r|>0.98)": dict(select=True, corr_threshold=0.98),
    "PCA 95% variance": dict(pca_components=0.95),
    "PCA 99% variance": dict(pca_components=0.99),
}
REG_LOO: dict[str, dict] = {
    "fix_level": dict(fix_level=False),
    "split kategori": dict(split_categories=False),
    "median per kelompok": dict(group_impute=False),
    "infer kiper": dict(infer_kiper=False),
    "log1p uang": dict(log1p=False),
    "flag missing": dict(missing_flags=False),
    "detail posisi_utama": dict(keep_posisi_detail=False),
    "seleksi fitur": dict(select=False),
    "seleksi fitur |r|>0.95 (bukan 0.98)": dict(corr_threshold=0.95),
}
REG_EXTRA: dict[str, dict] = {
    "kiper_rata": dict(kiper_mean=True),
    "bmi": dict(bmi=True),
    "PCA 99% variance": dict(pca_components=0.99),
    "MI top-40": dict(mi_top_k=40),
}


def _evaluate(builder, cfg: dict, X, y, model, cv, metrics) -> pd.Series:
    res = cross_validate(model, X, y, cv=cv, metrics=metrics, preprocessor=builder(**cfg))
    row = {}
    for k in metrics:
        row[f"{k}_mean"] = res.mean(k)
        row[f"{k}_std"] = float(res.scores[k].std())
    probe = builder(**cfg).fit(X, y)
    row["n_fitur"] = probe.transform(X.head(5)).shape[1]
    return pd.Series(row)


def _run(builder, base, steps, loo, extra, final, X, y, model, cv, metrics) -> pd.DataFrame:
    rows: dict[str, pd.Series] = {}
    rows["baseline (impute + scale)"] = _evaluate(builder, base, X, y, model, cv, metrics)
    for name, over in steps.items():
        rows[f"+ {name}"] = _evaluate(builder, {**base, **over}, X, y, model, cv, metrics)
    rows["FINAL (default pipeline)"] = _evaluate(builder, final, X, y, model, cv, metrics)
    for name, over in loo.items():
        rows[f"final - {name}"] = _evaluate(builder, {**final, **over}, X, y, model, cv, metrics)
    for name, over in extra.items():
        rows[f"final + {name}"] = _evaluate(builder, {**final, **over}, X, y, model, cv, metrics)
    return pd.DataFrame(rows).T.rename_axis("konfigurasi")


def run_classification_ablation(X, y, final: dict | None = None) -> pd.DataFrame:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    model = LogisticRegression(max_iter=3000, random_state=SEED)
    return _run(build_classification_pipeline, CLF_BASE, CLF_STEPS, CLF_LOO, CLF_EXTRA, final or {},
                X, y, model, cv, CLASSIFICATION_METRICS)


def run_regression_ablation(X, y, final: dict | None = None) -> pd.DataFrame:
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    return _run(build_regression_pipeline, REG_BASE, REG_STEPS, REG_LOO, REG_EXTRA, final or {},
                X, y, LinearRegression(), cv, REGRESSION_METRICS)
