"""Decision Tree Learning C4.5 from scratch.

PIC: Orang 2 (T-01 core, T-02 null handling, T-03 pruning, T-04 save/load
+ banding sklearn, bonus gambar tree top_n).

Syarat spek (Cakupan poin 1):
- minimal bisa menangani fitur numerik DAN kategorikal
- bisa menangani null values
Pembanding sklearn: DecisionTreeClassifier(criterion="entropy", ccp_alpha=...)
"""
from __future__ import annotations

import numpy as np

from src.models.base import BaseClassifier


class C45DecisionTree(BaseClassifier):
    def __init__(
        self,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_gain_ratio: float = 0.0,
        pruning: str | None = None,  # metode ikut transkrip kuliah
        random_state: int | None = None,
    ):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_gain_ratio = min_gain_ratio
        self.pruning = pruning
        self.random_state = random_state

    def fit(self, X, y) -> "C45DecisionTree":
        # TODO(Orang 2): set self.classes_, self.tree_, dst.
        raise NotImplementedError

    def predict(self, X) -> np.ndarray:
        self._check_is_fitted()
        raise NotImplementedError

    def predict_proba(self, X) -> np.ndarray:
        self._check_is_fitted()
        raise NotImplementedError
