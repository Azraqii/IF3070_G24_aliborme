"""Preprocessing track regresi (rating pemain sepak bola, target `target`).

Urutan langkah di pipeline final:
    FixLevelLiga -> CategoryProcessor -> GroupMedianImputer -> Log1pColumns
    -> AttributeConstructor (opsional) -> OneHotDF -> StandardScalerDF
    -> FeatureSelector -> PCADF (opsional)

Semua statistik (median per kelompok, kategori, mean/std, seleksi, PCA)
dihitung dari data train (lihat `common.py`).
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
)

UNKNOWN = "Tidak Diketahui"
MONEY_COLS = ("nilai_pasar", "gaji", "klausul_pelepasan")
KIPER_COLS = ("kiper_menyelam", "kiper_menangkap", "kiper_menendang",
              "kiper_posisi", "kiper_refleks")
# Kolom profil: diimputasi dengan median global. Sisanya (atribut teknis dan
# kiper) diimputasi dengan median per kelompok posisi.
PROFILE_COLS = ("potensi", "nilai_pasar", "gaji", "usia", "tinggi_cm", "berat_kg",
                "level_liga", "kaki_lemah", "gerakan_skill", "reputasi_internasional",
                "klausul_pelepasan")
# Ambang kiper_menyelam untuk menandai kiper ketika posisi_utama hilang. Di
# train: kiper berlabel min 44 (q01 = 48), non-kiper berlabel q99 = 16.
KIPER_THRESHOLD = 40

POSITION_GROUP = {
    "Kiper": "Kiper",
    "Bek Tengah": "Bek", "Bek Kanan": "Bek", "Bek Kiri": "Bek",
    "Gelandang Bertahan": "Gelandang", "Gelandang Tengah": "Gelandang",
    "Gelandang Serang": "Gelandang", "Gelandang Kanan": "Gelandang",
    "Gelandang Kiri": "Gelandang",
    "Penyerang Tengah": "Penyerang", "Penyerang Sayap Kanan": "Penyerang",
    "Penyerang Sayap Kiri": "Penyerang",
}


class FixLevelLiga(DFTransformer):
    """`level_liga` berisi noise desimal (mis. 1.0145): bulatkan lalu clip 1-4."""

    def __init__(self, col="level_liga", low=1, high=4):
        self.col = col
        self.low = low
        self.high = high

    def fit(self, X, y=None):
        self._as_df(X)
        return self

    def transform(self, X):
        X = self._as_df(X).copy()
        if self.col in X.columns:
            X[self.col] = X[self.col].round().clip(self.low, self.high)
        return X


class CategoryProcessor(DFTransformer):
    """Isi kategori hilang dan turunkan kelompok kategori (aturan tetap).

    * `posisi_utama` NaN -> "Tidak Diketahui".
    * `kelompok_posisi` (Kiper/Bek/Gelandang/Penyerang) dari 12 posisi. Kalau
      posisi hilang tapi `kiper_menyelam` >= `kiper_threshold`, kelompoknya
      "Kiper" (`infer_kiper=True`); kolom itu tidak pernah hilang.
    * `tipe_badan` NaN -> "Tidak Diketahui"; `tipe_badan_dasar` =
      Normal/Kurus/Kekar/Unik/Tidak Diketahui. Kelompok tinggi sudah diwakili
      `tinggi_cm`.
    * `kaki_dominan` NaN -> "Tidak Diketahui".
    Pemetaan berupa aturan tetap (bukan statistik data), jadi bebas leakage.
    """

    def __init__(self, infer_kiper=True, kiper_threshold=KIPER_THRESHOLD):
        self.infer_kiper = infer_kiper
        self.kiper_threshold = kiper_threshold

    def fit(self, X, y=None):
        self._as_df(X)
        return self

    def transform(self, X):
        X = self._as_df(X).copy()
        pos = X["posisi_utama"].fillna(UNKNOWN)
        grp = pos.map(POSITION_GROUP).fillna(UNKNOWN)
        if self.infer_kiper and "kiper_menyelam" in X.columns:
            grp = grp.mask((pos == UNKNOWN) & (X["kiper_menyelam"] >= self.kiper_threshold), "Kiper")
        X["posisi_utama"] = pos
        X["kelompok_posisi"] = grp
        tb = X["tipe_badan"].fillna(UNKNOWN)
        X["tipe_badan"] = tb
        X["tipe_badan_dasar"] = tb.where(tb == UNKNOWN, tb.str.split(" ").str[0])
        X["kaki_dominan"] = X["kaki_dominan"].fillna(UNKNOWN)
        return X


class GroupMedianImputer(DFTransformer):
    """Imputasi median dari train.

    * Atribut teknis dan kiper (semua numerik di luar `PROFILE_COLS`): median
      per `group_col`; kelompok yang tidak ada di train memakai median global.
    * Kolom profil: median global.
    `group_col=None` -> semua kolom pakai median global.
    `add_missing_flags=True` menambah `<kolom>_hilang` untuk kolom profil yang
    punya NaN di train.
    """

    def __init__(self, group_col="kelompok_posisi", profile_cols=PROFILE_COLS,
                 add_missing_flags=False):
        self.group_col = group_col
        self.profile_cols = profile_cols
        self.add_missing_flags = add_missing_flags

    def fit(self, X, y=None):
        X = self._as_df(X)
        num = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
        self.num_cols_ = num
        self.global_ = X[num].median()
        grouped = self.group_col is not None and self.group_col in X.columns
        self.group_cols_ = [c for c in num if c not in self.profile_cols] if grouped else []
        self.group_medians_ = (X.groupby(self.group_col)[self.group_cols_].median()
                               if grouped and self.group_cols_ else None)
        self.flag_cols_ = ([c for c in num if c in self.profile_cols and X[c].isna().any()]
                           if self.add_missing_flags else [])
        return self

    def transform(self, X):
        X = self._as_df(X).copy()
        self._check_columns(X, self.num_cols_)
        for c in self.flag_cols_:
            X[f"{c}_hilang"] = X[c].isna().astype(float)
        if self.group_medians_ is not None:
            for c in self.group_cols_:
                per_row = X[self.group_col].map(self.group_medians_[c])
                X[c] = X[c].fillna(per_row).fillna(self.global_[c])
        X[self.num_cols_] = X[self.num_cols_].fillna(self.global_)
        return X


class Log1pColumns(DFTransformer):
    """log1p untuk kolom uang yang sangat miring (ada nilai 0, jadi bukan log biasa)."""

    def __init__(self, cols=MONEY_COLS):
        self.cols = cols

    def fit(self, X, y=None):
        X = self._as_df(X)
        self.cols_ = [c for c in self.cols if c in X.columns]
        return self

    def transform(self, X):
        X = self._as_df(X).copy()
        for c in self.cols_:
            X[c] = np.log1p(X[c])
        return X


class AttributeConstructor(DFTransformer):
    """Atribut turunan (opsional, dipertahankan hanya kalau terbukti membantu di CV).

    * `kiper_rata`: rata-rata 5 atribut kiper.
    * `bmi`: berat_kg / (tinggi_cm / 100)^2.
    Dipasang SETELAH imputasi. Rumusnya tetap, tidak belajar dari data.
    """

    def __init__(self, kiper_mean=False, bmi=False):
        self.kiper_mean = kiper_mean
        self.bmi = bmi

    def fit(self, X, y=None):
        self._as_df(X)
        return self

    def transform(self, X):
        X = self._as_df(X).copy()
        if self.kiper_mean:
            X["kiper_rata"] = X[list(KIPER_COLS)].mean(axis=1)
        if self.bmi:
            X["bmi"] = X["berat_kg"] / (X["tinggi_cm"] / 100.0) ** 2
        return X


class OneHotDF(DFTransformer):
    """One-hot untuk `cols` (kategori dari train); kolom teks lain dibuang.

    Kategori baru di test (atau NaN) tidak error: semua dummy-nya 0. Dengan
    `drop_reference=True`, satu kategori acuan per kolom dibuang (acuan =
    "Tidak Diketahui" bila ada, kalau tidak yang paling sering di train) supaya
    dummy tidak collinear dengan intercept (penting buat normal equation).
    Kategori tak dikenal di test otomatis jatuh ke acuan.
    """

    def __init__(self, cols=("kaki_dominan", "kelompok_posisi", "tipe_badan_dasar"),
                 drop_reference=True):
        self.cols = cols
        self.drop_reference = drop_reference

    def fit(self, X, y=None):
        X = self._as_df(X)
        self._check_columns(X, self.cols)
        self.numeric_cols_ = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
        self.categories_: dict[str, list[str]] = {}
        for c in self.cols:
            counts = X[c].dropna().astype(str).value_counts()
            cats = sorted(counts.index)
            if self.drop_reference and len(cats) > 1:
                ref = UNKNOWN if UNKNOWN in cats else counts.index[0]
                cats = [k for k in cats if k != ref]
            self.categories_[c] = cats
        return self

    def transform(self, X):
        X = self._as_df(X)
        self._check_columns(X, list(self.numeric_cols_) + list(self.cols))
        parts = [X[self.numeric_cols_].astype(float)]
        dummies = {}
        for c, cats in self.categories_.items():
            s = X[c].astype(str).where(X[c].notna(), None)
            for k in cats:
                dummies[f"{c}={k}"] = (s == k).astype(float)
        parts.append(pd.DataFrame(dummies, index=X.index))
        return pd.concat(parts, axis=1)


# ====================================================================== #
# Pipeline final
# ====================================================================== #
def build_regression_pipeline(
    scale: bool = True,
    select: bool = True,
    pca_components=None,
    *,
    fix_level: bool = True,
    split_categories: bool = True,
    keep_posisi_detail: bool = True,
    infer_kiper: bool = True,
    group_impute: bool = True,
    missing_flags: bool = True,
    log1p: bool = True,
    kiper_mean: bool = False,
    bmi: bool = False,
    corr_threshold: float | None = 0.98,
    mi_top_k: int | None = None,
) -> Pipeline:
    """Rakit pipeline preprocessing regresi.

    Parameter utama:
        scale: StandardScaler semua fitur (WAJIB untuk Linear Regression GD).
        select: seleksi fitur (variance~0 + korelasi tinggi).
        pca_components: None = off; int / float 0-1 = jumlah / explained var.
    Parameter keyword-only mengatur tiap langkah (dipakai untuk ablation).
    `split_categories=False` memakai `posisi_utama` dan `tipe_badan` mentah
    (hanya diisi "Tidak Diketahui") sebagai pembanding baseline.
    Default = konfigurasi terbaik hasil ablation CV (lihat output/ablation_regresi.csv):
    flag missing dan detail posisi_utama membantu; kiper_rata, bmi, dan PCA tidak.
    corr_threshold 0.98 (bukan 0.95) karena 0.95 membuang atribut kiper yang
    berkorelasi dengan dummy kelompok Kiper dan menaikkan RMSE.
    """
    if pca_components is not None and not scale:
        raise ValueError("PCA butuh scale=True")

    if split_categories:
        ohe_cols = ["kaki_dominan", "kelompok_posisi", "tipe_badan_dasar"]
        if keep_posisi_detail:
            ohe_cols.append("posisi_utama")
    else:
        ohe_cols = ["kaki_dominan", "posisi_utama", "tipe_badan"]

    steps: list[tuple[str, object]] = []
    if fix_level:
        steps.append(("fix_level", FixLevelLiga()))
    steps.append(("categories", CategoryProcessor(infer_kiper=infer_kiper)))
    steps.append(("impute", GroupMedianImputer(
        group_col="kelompok_posisi" if group_impute else None,
        add_missing_flags=missing_flags)))
    if log1p:
        steps.append(("log1p", Log1pColumns()))
    if kiper_mean or bmi:
        steps.append(("construct", AttributeConstructor(kiper_mean=kiper_mean, bmi=bmi)))
    steps.append(("onehot", OneHotDF(cols=tuple(ohe_cols))))
    if scale:
        steps.append(("scale", StandardScalerDF()))
    if select:
        steps.append(("select", FeatureSelector(
            corr_threshold=corr_threshold, mi_top_k=mi_top_k, task="regression")))
    if pca_components is not None:
        steps.append(("pca", PCADF(n_components=pca_components)))
    return Pipeline(steps)
