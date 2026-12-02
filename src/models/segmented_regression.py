"""Linear Regression per posisi (segmented), dibangun di atas LinearRegressionScratch.

Rating pemain dihitung dengan bobot atribut yang beda tiap posisi, jadi satu
model linear per `posisi_utama` jauh lebih pas daripada satu model global.
Grup dibaca dari kolom one-hot `posisi_utama=...` keluaran pipeline (nilai > 0
setelah scaling = anggota grup). Nggak bikin kolom baru: tiap model cuma
dilatih di subset baris, dan kolom one-hot posisi dibuang karena konstan di grup.

- pool_sides: posisi kiri digabung dengan kanan (bobot rating simetris).
- Nilai kosong (NaN) di X: baris itu diprediksi model yang dilatih TANPA kolom
  tersebut (reduced-feature model, Saar-Tsechansky & Provost 2007), bukan
  ditebak median. Tiap model dilatih hanya di baris yang kolomnya lengkap.
- Baris tanpa posisi: kiper (kelompok_posisi=Kiper hasil infer pipeline) pakai
  model Kiper; sisanya rata-rata berbobot softmax(prediksi / temperature) dari
  model non-kiper (rating = rating di posisi terbaik; temperature 0 = max),
  dikoreksi bias_ = rata-rata selisih di baris train tanpa posisi.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from src.models.base import BaseRegressor
from src.models.linear_regression import LinearRegressionScratch

POS, KIPER = "posisi_utama=", "kelompok_posisi=Kiper"


class SegmentedLinearRegression(BaseRegressor):
    def __init__(self, solver: str = "normal", pool_sides: bool = True, temperature: float = 1.0,
                 min_rows: int = 100, max_missing: int = 4):
        self.solver = solver
        self.pool_sides = pool_sides
        self.temperature = temperature
        self.min_rows = min_rows
        self.max_missing = max_missing

    def _groups(self, X) -> np.ndarray:
        cols = [c for c in X.columns if c.startswith(POS)]
        assert cols and KIPER in X.columns, "butuh one-hot posisi_utama dan kelompok_posisi dari pipeline"
        V = X[cols].to_numpy()
        g = np.where(V.max(1) > 0, np.array([c[len(POS):] for c in cols])[V.argmax(1)], "").astype(str)
        if self.pool_sides:
            g = np.char.replace(g, "Kiri", "Kanan")
        return np.where((g == "") & (X[KIPER].to_numpy() > 0), "Kiper", g)

    def _patterns(self, X) -> list[tuple]:
        nan = X[self.nan_cols_].isna().to_numpy()
        return [tuple(c for c, kosong in zip(self.nan_cols_, r) if kosong) for r in nan]

    def _predict_group(self, grp, X) -> np.ndarray:
        out = np.empty(len(X))
        pats = self._patterns(X)
        for p in set(pats):
            m = np.array([q == p for q in pats])
            feats, model = self.models_[(grp, p)]
            out[m] = model.predict(X.loc[m, feats])
        return out

    def _no_position(self, X) -> np.ndarray:
        P = np.array([self._predict_group(g, X) for g in self.groups_ if g != "Kiper"]).T
        if self.temperature == 0:
            return P.max(1)
        w = np.exp((P - P.max(1, keepdims=True)) / self.temperature)
        return (w * P).sum(1) / w.sum(1)

    def fit(self, X, y) -> "SegmentedLinearRegression":
        assert isinstance(X, pd.DataFrame), "X harus DataFrame (keluaran pipeline)"
        y = np.asarray(y, float)
        g = self._groups(X)
        features = [c for c in X.columns if not c.startswith((POS, "kelompok_posisi="))]
        self.nan_cols_ = [c for c in features if X[c].isna().any()]
        assert len(self.nan_cols_) <= self.max_missing, f"terlalu banyak kolom NaN: {self.nan_cols_}"
        self.groups_ = sorted(set(g) - {""})
        assert "Kiper" in self.groups_
        self.models_ = {}
        for grp in self.groups_:
            for k in range(len(self.nan_cols_) + 1):
                for miss in combinations(self.nan_cols_, k):
                    feats = [c for c in features if c not in miss]
                    m = (g == grp) & X[feats].notna().all(axis=1).to_numpy()
                    assert m.sum() >= self.min_rows, f"grup {grp} cuma {m.sum()} baris lengkap"
                    self.models_[(grp, miss)] = (feats, LinearRegressionScratch(solver=self.solver).fit(X.loc[m, feats], y[m]))
        na = g == ""
        self.bias_ = float((y[na] - self._no_position(X[na])).mean()) if na.any() else 0.0
        return self

    def predict(self, X) -> np.ndarray:
        self._check_is_fitted()
        g = self._groups(X)
        extra = set(X.columns[X.isna().any()]) - set(self.nan_cols_)
        assert not extra, f"kolom {extra} kosong di data baru tapi lengkap di train"
        out = np.empty(len(X))
        for grp in set(g):
            m = g == grp
            if grp == "":
                out[m] = self._no_position(X[m]) + self.bias_
            else:
                assert grp in self.groups_, f"posisi {grp} nggak ada di train"
                out[m] = self._predict_group(grp, X[m])
        return out
