"""Naive Bayes from scratch.

PIC: Orang 4 (B-01 core, B-02 save/load + banding sklearn, bonus graf
fitur-kelas, bonus cost-sensitive).

Dua jenis fitur didukung:
  - numerik  -> Gaussian: P(x | kelas) ~ Normal(mean_kelas, var_kelas)
  - kategorikal / diskrit -> frekuensi per kelas + Laplace smoothing
    (tambah `alpha` ke tiap hitungan supaya kategori yang tidak pernah muncul
    di satu kelas tidak membuat peluang jadi nol).

Fitur mana yang kategorikal ditentukan lewat `categorical_features`
(daftar nama kolom atau indeks). Kalau None, semua fitur dianggap numerik
(mirip GaussianNB di scikit-learn, jadi bisa dibandingkan apple-to-apple).

NaN: fitur yang NaN pada suatu baris dilewati (tidak ikut dihitung) untuk
baris itu, jadi data tanpa imputasi pun tetap bisa diprediksi.

Perhitungan dilakukan dalam bentuk log supaya perkalian banyak peluang kecil
tidak underflow (menjadi 0).

Pembanding sklearn: GaussianNB / CategoricalNB.
"""
from __future__ import annotations

import numpy as np

from src.models.base import BaseClassifier


class NaiveBayesScratch(BaseClassifier):
    def __init__(
        self,
        var_smoothing: float = 1e-9,
        alpha: float = 1.0,  # Laplace smoothing fitur kategorikal
        categorical_features: list | None = None,
    ):
        self.var_smoothing = var_smoothing
        self.alpha = alpha
        self.categorical_features = categorical_features

    # ------------------------------------------------------------------ #
    # Helper
    # ------------------------------------------------------------------ #
    def _resolve_categorical(self, columns, n_features: int) -> list[int]:
        """Ubah categorical_features (nama atau indeks) jadi daftar indeks kolom."""
        if not self.categorical_features:
            return []
        idx = []
        for c in self.categorical_features:
            if isinstance(c, (int, np.integer)):
                idx.append(int(c))
            elif columns is not None and c in list(columns):
                idx.append(list(columns).index(c))
            else:
                raise ValueError(f"Fitur kategorikal '{c}' tidak ditemukan.")
        if any(i < 0 or i >= n_features for i in idx):
            raise ValueError("Indeks fitur kategorikal di luar jangkauan.")
        return sorted(set(idx))

    @staticmethod
    def _to_float_array(X) -> np.ndarray:
        arr = X.to_numpy() if hasattr(X, "to_numpy") else np.asarray(X)
        return arr.astype(float)

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #
    def fit(self, X, y) -> "NaiveBayesScratch":
        columns = list(X.columns) if hasattr(X, "columns") else None
        X = self._to_float_array(X)
        y = np.asarray(y).ravel()
        if X.ndim != 2 or X.shape[0] != y.shape[0]:
            raise ValueError("Bentuk X dan y tidak cocok.")

        n_samples, n_features = X.shape
        cat_idx = self._resolve_categorical(columns, n_features)
        num_idx = [j for j in range(n_features) if j not in cat_idx]

        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        self.n_features_in_ = n_features
        self.feature_names_ = columns
        self.cat_idx_ = cat_idx
        self.num_idx_ = num_idx

        # Prior kelas: P(kelas) = jumlah baris kelas / total baris
        counts = np.array([(y == c).sum() for c in self.classes_], dtype=float)
        self.class_count_ = counts
        self.class_prior_ = counts / counts.sum()

        # --- Fitur numerik: mean dan variansi per kelas (abaikan NaN) ---
        theta = np.zeros((n_classes, len(num_idx)))
        var = np.zeros((n_classes, len(num_idx)))
        if num_idx:
            Xn = X[:, num_idx]
            # epsilon seperti sklearn: var_smoothing * variansi terbesar antar fitur,
            # supaya variansi 0 (fitur konstan di satu kelas) tidak membagi dengan 0
            epsilon = self.var_smoothing * np.nanmax(np.nanvar(Xn, axis=0))
            if not np.isfinite(epsilon) or epsilon <= 0:
                epsilon = 1e-12
            for k, c in enumerate(self.classes_):
                Xc = Xn[y == c]
                with np.errstate(all="ignore"):
                    theta[k] = np.nan_to_num(np.nanmean(Xc, axis=0))
                    var[k] = np.nan_to_num(np.nanvar(Xc, axis=0))
            var = var + epsilon
            self.epsilon_ = float(epsilon)
        self.theta_ = theta
        self.var_ = var

        # --- Fitur kategorikal: log P(nilai | kelas) dengan Laplace smoothing ---
        self.categories_ = {}
        self.cat_log_prob_ = {}
        for j in cat_idx:
            col = X[:, j]
            cats = np.unique(col[~np.isnan(col)])
            K = len(cats)
            table = np.zeros((n_classes, K))
            for k, c in enumerate(self.classes_):
                colc = col[y == c]
                colc = colc[~np.isnan(colc)]
                cnt = np.array([(colc == v).sum() for v in cats], dtype=float)
                table[k] = np.log((cnt + self.alpha) / (cnt.sum() + self.alpha * K))
            self.categories_[j] = cats
            self.cat_log_prob_[j] = table
        return self

    # ------------------------------------------------------------------ #
    # Inference
    # ------------------------------------------------------------------ #
    def _joint_log_likelihood(self, X) -> np.ndarray:
        """log P(kelas) + jumlah log P(fitur | kelas), bentuk (n_samples, n_classes)."""
        X = self._to_float_array(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Model dilatih dengan {self.n_features_in_} fitur, "
                f"tapi X punya {X.shape[1]}."
            )
        n_samples = X.shape[0]
        n_classes = len(self.classes_)
        jll = np.tile(np.log(self.class_prior_), (n_samples, 1))

        # Gaussian: log N(x; mean, var) = -0.5*log(2*pi*var) - (x-mean)^2 / (2*var)
        if self.num_idx_:
            Xn = X[:, self.num_idx_]
            mask = ~np.isnan(Xn)
            Xn0 = np.where(mask, Xn, 0.0)
            for k in range(n_classes):
                ll = -0.5 * np.log(2.0 * np.pi * self.var_[k]) \
                     - (Xn0 - self.theta_[k]) ** 2 / (2.0 * self.var_[k])
                jll[:, k] += np.where(mask, ll, 0.0).sum(axis=1)

        # Kategorikal: ambil log-prob dari tabel; nilai baru -> smoothing murni
        for j in self.cat_idx_:
            cats = self.categories_[j]
            table = self.cat_log_prob_[j]
            col = X[:, j]
            pos = np.searchsorted(cats, col)
            pos_c = np.clip(pos, 0, len(cats) - 1)
            known = (~np.isnan(col)) & (cats[pos_c] == col)
            for k in range(n_classes):
                add = np.where(known, table[k][pos_c], 0.0)  # nilai baru: diabaikan
                jll[:, k] += np.where(np.isnan(col), 0.0, add)
        return jll

    def predict_proba(self, X) -> np.ndarray:
        self._check_is_fitted()
        jll = self._joint_log_likelihood(X)
        # log-sum-exp: kurangi nilai terbesar dulu supaya exp() tidak overflow
        jll = jll - jll.max(axis=1, keepdims=True)
        p = np.exp(jll)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X) -> np.ndarray:
        self._check_is_fitted()
        jll = self._joint_log_likelihood(X)
        return self.classes_[np.argmax(jll, axis=1)]