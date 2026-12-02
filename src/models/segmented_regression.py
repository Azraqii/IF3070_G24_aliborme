"""Linear Regression per posisi (segmented), dibangun di atas LinearRegressionScratch.

Rating pemain dihitung dengan bobot atribut yang beda tiap posisi, jadi satu
model linear per `posisi_utama` jauh lebih pas daripada satu model global.
Grup dibaca dari kolom one-hot `posisi_utama=...` keluaran pipeline (nilai > 0
setelah scaling = anggota grup). Nggak bikin kolom baru: tiap model cuma
dilatih di subset baris, dan kolom one-hot posisi dibuang karena konstan di grup.

- pool_sides: posisi kiri digabung dengan kanan (bobot rating simetris).
- Baris tanpa posisi: kiper (kelompok_posisi=Kiper hasil infer pipeline) pakai
  model Kiper; sisanya pakai prediksi tertinggi dari model non-kiper (rating =
  rating di posisi terbaik) dikoreksi bias_ = rata-rata selisih di baris train
  tanpa posisi.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.base import BaseRegressor
from src.models.linear_regression import LinearRegressionScratch

POS, KIPER = "posisi_utama=", "kelompok_posisi=Kiper"


class SegmentedLinearRegression(BaseRegressor):
    def __init__(self, solver: str = "normal", pool_sides: bool = True, min_rows: int = 100):
        self.solver = solver
        self.pool_sides = pool_sides
        self.min_rows = min_rows

    def _groups(self, X) -> tuple[np.ndarray, np.ndarray]:
        cols = [c for c in X.columns if c.startswith(POS)]
        assert cols and KIPER in X.columns, "butuh one-hot posisi_utama dan kelompok_posisi dari pipeline"
        V = X[cols].to_numpy()
        g = np.where(V.max(1) > 0, np.array([c[len(POS):] for c in cols])[V.argmax(1)], "")
        if self.pool_sides:
            g = np.char.replace(g.astype(str), "Kiri", "Kanan")
        return g, X[KIPER].to_numpy() > 0

    def _max_outfield(self, X) -> np.ndarray:
        return np.max([m.predict(X[self.features_]) for g, m in self.models_.items() if g != "Kiper"], axis=0)

    def fit(self, X, y) -> "SegmentedLinearRegression":
        assert isinstance(X, pd.DataFrame), "X harus DataFrame (keluaran pipeline)"
        y = np.asarray(y, float)
        g, kiper = self._groups(X)
        self.features_ = [c for c in X.columns if not c.startswith((POS, "kelompok_posisi="))]
        self.models_ = {}
        for grp in np.unique(g[g != ""]):
            m = g == grp
            assert m.sum() >= self.min_rows, f"grup {grp} cuma {m.sum()} baris"
            self.models_[grp] = LinearRegressionScratch(solver=self.solver).fit(X.loc[m, self.features_], y[m])
        assert "Kiper" in self.models_
        na = (g == "") & ~kiper
        self.bias_ = float((y[na] - self._max_outfield(X[na])).mean()) if na.any() else 0.0
        return self

    def predict(self, X) -> np.ndarray:
        self._check_is_fitted()
        g, kiper = self._groups(X)
        g = np.where((g == "") & kiper, "Kiper", g)
        out = np.empty(len(X))
        na = g == ""
        if na.any():
            out[na] = self._max_outfield(X[na]) + self.bias_
        for grp in np.unique(g[~na]):
            assert grp in self.models_, f"posisi {grp} nggak ada di train"
            m = g == grp
            out[m] = self.models_[grp].predict(X.loc[m, self.features_])
        return out
