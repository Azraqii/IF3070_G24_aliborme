"""Transformer umum yang dipakai kedua track (klasifikasi dan regresi).

Kontrak semua transformer di paket ini:
  * `fit(X, y=None)`, `transform(X)`, `fit_transform(X, y=None)`;
  * input dan output `pandas.DataFrame` (nama kolom dan index dipertahankan);
  * semua statistik (mean, std, kuantil, kategori, pilihan fitur, komponen PCA)
    HANYA dihitung di `fit` dari data train. `transform` tidak pernah
    mengubah atribut hasil fit.

Persiapan data boleh memakai sklearn (template tugas: "Preparation steps may
use sklearn"), jadi `BaseEstimator`/`TransformerMixin`/`PCA`/`mutual_info_*`
dipakai di sini.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

from src.config import SEED


class DFTransformer(BaseEstimator, TransformerMixin):
    """Basis: `fit_transform(X, y)` dari TransformerMixin, output DataFrame."""

    @staticmethod
    def _as_df(X) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Transformer preprocessing menerima pandas.DataFrame")
        return X

    def _check_columns(self, X: pd.DataFrame, cols) -> None:
        missing = [c for c in cols if c not in X.columns]
        if missing:
            raise KeyError(f"Kolom tidak ada di input: {missing}")


# ====================================================================== #
# Scaling
# ====================================================================== #
class StandardScalerDF(DFTransformer):
    """z = (x - mean) / std, mean dan std (ddof=0) dari train, NaN diabaikan.

    Kolom konstan di train (std = 0) dibiarkan 0 setelah dikurangi mean.
    """

    def fit(self, X, y=None):
        X = self._as_df(X)
        self.columns_ = list(X.columns)
        self.mean_ = X.mean(skipna=True)
        std = X.std(ddof=0, skipna=True)
        self.scale_ = std.where(std > 0, 1.0)
        return self

    def transform(self, X):
        X = self._as_df(X)
        self._check_columns(X, self.columns_)
        return (X[self.columns_].astype(float) - self.mean_) / self.scale_


# ====================================================================== #
# Seleksi fitur
# ====================================================================== #
class FeatureSelector(DFTransformer):
    """Seleksi fitur filter, semuanya dihitung dari train.

    1. Buang fitur dengan variance <= `var_threshold` (konstan).
    2. Dari tiap pasangan dengan |r| > `corr_threshold`, buang satu fitur yang
       |korelasi ke target|-nya lebih kecil (seri: buang yang namanya
       belakangan secara urutan kolom).
    3. Opsional: simpan `mi_top_k` fitur dengan mutual information tertinggi
       (butuh data tanpa NaN; `task` = 'classification' / 'regression').

    Hasil: `selected_` (daftar kolom terpilih) dan `dropped_` (kolom -> alasan).
    Set `corr_threshold=None` dan `mi_top_k=None` untuk hanya membuang konstan.
    """

    def __init__(self, var_threshold=1e-12, corr_threshold=0.95, mi_top_k=None,
                 task="classification"):
        self.var_threshold = var_threshold
        self.corr_threshold = corr_threshold
        self.mi_top_k = mi_top_k
        self.task = task

    def fit(self, X, y=None):
        X = self._as_df(X)
        if y is None and (self.corr_threshold is not None or self.mi_top_k):
            raise ValueError("FeatureSelector butuh y untuk korelasi / MI")
        y_s = None if y is None else pd.Series(np.asarray(y, dtype=float), index=X.index)

        self.dropped_: dict[str, str] = {}
        var = X.var(ddof=0)
        for c in var.index[var <= self.var_threshold]:
            self.dropped_[c] = "variance~0"
        keep = [c for c in X.columns if c not in self.dropped_]

        if self.corr_threshold is not None and len(keep) > 1:
            corr = X[keep].corr().abs().fillna(0.0)
            ty = X[keep].apply(lambda s: s.corr(y_s)).abs().fillna(0.0)
            iu = np.triu_indices(len(keep), k=1)
            pairs = [(corr.iat[i, j], keep[i], keep[j]) for i, j in zip(*iu)
                     if corr.iat[i, j] > self.corr_threshold]
            pairs.sort(key=lambda t: (-t[0], keep.index(t[1]), keep.index(t[2])))
            for r, a, b in pairs:
                if a in self.dropped_ or b in self.dropped_:
                    continue
                drop, other = (a, b) if ty[a] < ty[b] else (b, a)
                self.dropped_[drop] = f"|r|={r:.3f} dengan {other}"
            keep = [c for c in keep if c not in self.dropped_]

        if self.mi_top_k and len(keep) > self.mi_top_k:
            mi_fn = mutual_info_classif if self.task == "classification" else mutual_info_regression
            yy = np.asarray(y)
            mi = pd.Series(mi_fn(X[keep].to_numpy(float), yy, random_state=SEED), index=keep)
            top = list(mi.sort_values(ascending=False, kind="stable").index[: self.mi_top_k])
            for c in keep:
                if c not in top:
                    self.dropped_[c] = "MI rendah"
            keep = [c for c in keep if c in top]

        self.selected_ = keep
        return self

    def transform(self, X):
        X = self._as_df(X)
        self._check_columns(X, self.selected_)
        return X[self.selected_]


# ====================================================================== #
# PCA
# ====================================================================== #
class PCADF(DFTransformer):
    """PCA sklearn pada data yang sudah di-scale, output DataFrame `pc1..pcK`.

    `n_components`: int (jumlah komponen) atau float 0-1 (target explained
    variance kumulatif). Komponen dihitung dari train saja.
    """

    def __init__(self, n_components=0.95):
        self.n_components = n_components

    def fit(self, X, y=None):
        X = self._as_df(X)
        if X.isna().any().any():
            raise ValueError("PCA tidak menerima NaN; imputasi dulu")
        self.pca_ = PCA(n_components=self.n_components, svd_solver="full", random_state=SEED)
        self.pca_.fit(X.to_numpy(float))
        self.columns_ = list(X.columns)
        self.explained_variance_ratio_ = self.pca_.explained_variance_ratio_
        self.names_ = [f"pc{i + 1}" for i in range(self.pca_.n_components_)]
        return self

    def transform(self, X):
        X = self._as_df(X)
        self._check_columns(X, self.columns_)
        Z = self.pca_.transform(X[self.columns_].to_numpy(float))
        return pd.DataFrame(Z, index=X.index, columns=self.names_)


# ====================================================================== #
# Helper
# ====================================================================== #
def binary_columns(X: pd.DataFrame) -> list[str]:
    """Kolom dengan <= 2 nilai unik (non-NaN): flag biner / dummy."""
    return [c for c in X.columns if X[c].dropna().nunique() <= 2]
