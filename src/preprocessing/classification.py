"""Preprocessing track klasifikasi (deteksi phishing, target `target`).

Urutan langkah di pipeline final:
    SentinelToNaN -> FixInvalidValues -> ImputerDF (opsional) -> Log1pSkewed
    -> Winsorizer -> StandardScalerDF (opsional) -> FeatureSelector (opsional)
    -> PCADF (opsional)

Semua statistik dihitung dari data train (lihat `common.py`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.preprocessing.common import (
    DFTransformer,
    FeatureSelector,
    PCADF,
    StandardScalerDF,
    binary_columns,
)

# Kolom yang memakai -1 sebagai "tidak tersedia" (hasil EDA D-01).
SENTINEL_COLS = ("usia_domain", "durasi_registrasi_domain")
# Rasio yang secara definisi 0-1 tapi ada nilai 2.0 (143 baris di train).
# CATATAN: rasio_media_internal/eksternal sengaja TIDAK di-clip; skalanya 0-100
# (persen) dan itu nilai valid, bukan error.
RATIO_CLIP_COLS = ("rasio_redirect_eksternal",)
# Deskripsi Kaggle: biner, tapi data berisi 0-3.
REPORT_COL = "laporan_statistik"


class SentinelToNaN(DFTransformer):
    """Ubah nilai sentinel (-1) jadi NaN, plus flag `<kolom>_tidak_tersedia`."""

    def __init__(self, cols=SENTINEL_COLS, sentinel=-1, add_flag=True):
        self.cols = cols
        self.sentinel = sentinel
        self.add_flag = add_flag

    def fit(self, X, y=None):
        X = self._as_df(X)
        self.cols_ = [c for c in self.cols if c in X.columns]
        return self

    def transform(self, X):
        X = self._as_df(X).copy()
        for c in self.cols_:
            mask = X[c] == self.sentinel
            if self.add_flag:
                X[f"{c}_tidak_tersedia"] = mask.astype(float)
            X[c] = X[c].mask(mask, np.nan)
        return X


class FixInvalidValues(DFTransformer):
    """Perbaiki nilai tidak valid.

    * `clip_cols`: di-clip ke [0, 1] (rasio).
    * `binarize_cols`: nilai > 0 jadi 1. Dipakai untuk `laporan_statistik`
      (EDA: nilai 1/2/3 sama-sama ~91% phishing vs 49% untuk 0, dan deskripsi
      Kaggle bilang kolom ini biner).
    Tanpa statistik yang dipelajari dari data, jadi tidak ada risiko leakage.
    """

    def __init__(self, clip_cols=RATIO_CLIP_COLS, binarize_cols=(REPORT_COL,)):
        self.clip_cols = clip_cols
        self.binarize_cols = binarize_cols

    def fit(self, X, y=None):
        X = self._as_df(X)
        self.clip_cols_ = [c for c in self.clip_cols if c in X.columns]
        self.binarize_cols_ = [c for c in self.binarize_cols if c in X.columns]
        return self

    def transform(self, X):
        X = self._as_df(X).copy()
        for c in self.clip_cols_:
            X[c] = X[c].clip(0.0, 1.0)
        for c in self.binarize_cols_:
            X[c] = (X[c] > 0).astype(float).where(X[c].notna(), np.nan)
        return X


class ImputerDF(DFTransformer):
    """Imputasi dari statistik train: modus untuk kolom biner, median lainnya.

    `add_missing_flags=True` menambah kolom `<kolom>_hilang` untuk kolom yang
    punya NaN di train.
    """

    def __init__(self, add_missing_flags=False):
        self.add_missing_flags = add_missing_flags

    def fit(self, X, y=None):
        X = self._as_df(X)
        self.columns_ = list(X.columns)
        bin_cols = set(binary_columns(X))
        fill = {}
        for c in X.columns:
            s = X[c].dropna()
            if c in bin_cols:
                fill[c] = float(s.mode().iloc[0]) if len(s) else 0.0
            else:
                fill[c] = float(s.median()) if len(s) else 0.0
        self.fill_ = pd.Series(fill)
        self.flag_cols_ = [c for c in X.columns if X[c].isna().any()] if self.add_missing_flags else []
        return self

    def transform(self, X):
        X = self._as_df(X)
        self._check_columns(X, self.columns_)
        out = X[self.columns_].astype(float)
        flags = {f"{c}_hilang": out[c].isna().astype(float) for c in self.flag_cols_}
        out = out.fillna(self.fill_)
        if flags:
            out = pd.concat([out, pd.DataFrame(flags, index=out.index)], axis=1)
        return out


class Log1pSkewed(DFTransformer):
    """log1p untuk kolom non-biner dengan skewness train > `threshold`.

    Daftar kolom ditentukan di `fit` dari train. Hanya kolom dengan nilai
    minimum >= 0 yang boleh di-log. Ambang 1.0 mengikuti aturan praktis
    "|skewness| > 1 = sangat miring" (Bulmer, 1979, Principles of Statistics).
    """

    def __init__(self, threshold=1.0):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = self._as_df(X)
        bins = set(binary_columns(X))
        skew = X.skew(skipna=True)
        self.skewness_ = skew
        self.cols_ = [
            c for c in X.columns
            if c not in bins and skew[c] > self.threshold and X[c].min() >= 0
        ]
        return self

    def transform(self, X):
        X = self._as_df(X).copy()
        for c in self.cols_:
            X[c] = np.log1p(X[c])
        return X


class Winsorizer(DFTransformer):
    """Clip ke kuantil [lower, upper] yang dihitung dari train (kolom non-biner).

    Kolom yang kuantil bawah dan atasnya sama (mayoritas nilai identik, mis.
    hampir semua 0) dilewati supaya tidak berubah jadi konstan dan kehilangan
    informasi pada nilai langkanya.
    """

    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = self._as_df(X)
        bins = set(binary_columns(X))
        self.bounds_: dict[str, tuple[float, float]] = {}
        for c in X.columns:
            if c in bins:
                continue
            lo, hi = X[c].quantile([self.lower, self.upper])
            if np.isfinite(lo) and np.isfinite(hi) and lo < hi:
                self.bounds_[c] = (float(lo), float(hi))
        return self

    def transform(self, X):
        X = self._as_df(X).copy()
        for c, (lo, hi) in self.bounds_.items():
            X[c] = X[c].clip(lo, hi)
        return X


# ====================================================================== #
# Pipeline final
# ====================================================================== #
def build_classification_pipeline(
    impute: bool = True,
    scale: bool = True,
    select: bool = True,
    pca_components=None,
    *,
    sentinel: bool = True,
    sentinel_flag: bool = False,
    fix_values: bool = True,
    binarize_report: bool = True,
    log1p: bool = True,
    winsorize: bool = True,
    missing_flags: bool = False,
    corr_threshold: float | None = 0.95,
    mi_top_k: int | None = None,
) -> Pipeline:
    """Rakit pipeline preprocessing klasifikasi.

    Parameter utama:
        impute: False -> NaN dipertahankan (dipakai C4.5 yang menangani null
            sendiri). PCA dan MI butuh impute=True.
        scale: standardisasi (tree dan Naive Bayes bisa tanpa scaling).
        select: seleksi fitur (variance~0 + korelasi tinggi).
        pca_components: None = off; int / float 0-1 = jumlah / explained var.
    Parameter keyword-only mengatur tiap langkah (dipakai untuk ablation).
    Default = konfigurasi terbaik hasil ablation CV (lihat output/ablation_klasifikasi.csv):
    flag sentinel, flag missing, PCA, dan MI tidak membantu AUC, jadi off.
    """
    if pca_components is not None and not (impute and scale):
        raise ValueError("PCA butuh impute=True dan scale=True")
    if mi_top_k is not None and not impute:
        raise ValueError("mi_top_k butuh impute=True")

    steps: list[tuple[str, object]] = []
    if sentinel:
        steps.append(("sentinel", SentinelToNaN(add_flag=sentinel_flag)))
    if fix_values:
        steps.append((
            "fix_values",
            FixInvalidValues(binarize_cols=(REPORT_COL,) if binarize_report else ()),
        ))
    if impute:
        steps.append(("impute", ImputerDF(add_missing_flags=missing_flags)))
    if log1p:
        steps.append(("log1p", Log1pSkewed()))
    if winsorize:
        steps.append(("winsorize", Winsorizer()))
    if scale:
        steps.append(("scale", StandardScalerDF()))
    if select:
        steps.append(("select", FeatureSelector(
            corr_threshold=corr_threshold, mi_top_k=mi_top_k, task="classification")))
    if pca_components is not None:
        steps.append(("pca", PCADF(n_components=pca_components)))
    if not steps:
        raise ValueError("Pipeline kosong: aktifkan minimal satu langkah")
    return Pipeline(steps)
