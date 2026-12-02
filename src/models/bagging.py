"""Bagging C4.5 from scratch: tiap pohon dilatih di sampel bootstrap baris dan
subset kolom acak, prediksi = rata-rata predict_proba semua pohon.

Nggak bikin fitur baru, cuma memilih baris/kolom yang dilihat tiap pohon.
Referensi: Breiman (1996) Bagging Predictors; Ho (1998) Random Subspace Method.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.base import BaseClassifier
from src.models.dtl_c45 import C45DecisionTree


class BaggedC45(BaseClassifier):
    def __init__(self, n_estimators: int = 60, max_features: float = 0.3, random_state: int | None = 42):
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.random_state = random_state

    def fit(self, X, y) -> "BaggedC45":
        assert isinstance(X, pd.DataFrame), "X harus DataFrame (keluaran pipeline)"
        assert self.n_estimators >= 1 and 0 < self.max_features <= 1
        y = np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        k = max(1, int(self.max_features * X.shape[1]))
        self.estimators_ = []
        for _ in range(self.n_estimators):
            rows = rng.integers(0, len(X), len(X))
            cols = list(rng.choice(X.columns, k, replace=False))
            self.estimators_.append((cols, C45DecisionTree().fit(X.iloc[rows][cols], y[rows])))
        self.classes_ = self.estimators_[0][1].classes_
        return self

    def predict_proba(self, X) -> np.ndarray:
        self._check_is_fitted()
        return np.mean([tree.predict_proba(X[cols]) for cols, tree in self.estimators_], axis=0)

    def predict(self, X) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(1)]
