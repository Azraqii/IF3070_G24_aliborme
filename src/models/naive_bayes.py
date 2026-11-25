"""Naive Bayes from scratch.

PIC: Orang 4 (B-01 core, B-02 save/load + banding sklearn, bonus graf
fitur-kelas, bonus cost-sensitive).

Dataset punya fitur numerik dan kategorikal, jadi pertimbangkan
Gaussian untuk numerik + Categorical (dengan Laplace smoothing) untuk
kategorikal. Pembanding sklearn: GaussianNB / CategoricalNB.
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

    def fit(self, X, y) -> "NaiveBayesScratch":
        # TODO(Orang 4): set self.classes_, self.class_prior_, dst.
        raise NotImplementedError

    def predict_proba(self, X) -> np.ndarray:
        self._check_is_fitted()
        raise NotImplementedError

    def predict(self, X) -> np.ndarray:
        self._check_is_fitted()
        raise NotImplementedError
