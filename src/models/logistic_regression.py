"""Logistic Regression from scratch dengan L1, L2, Elastic Net.

PIC: Orang 3 (L-01 core, L-02 regularisasi, L-03 save/load + banding
sklearn, bonus video kontur loss + lintasan (theta0, theta1), bonus optimizer).

Saran: simpan riwayat parameter per iterasi di `self.history_` supaya
bonus video bisa langsung dibuat dari model yang sudah di-fit.
"""
from __future__ import annotations

import numpy as np

from src.models.base import BaseClassifier


class LogisticRegressionScratch(BaseClassifier):
    def __init__(
        self,
        penalty: str | None = None,  # None | "l1" | "l2" | "elasticnet"
        C: float = 1.0,
        l1_ratio: float = 0.5,  # dipakai kalau penalty="elasticnet"
        learning_rate: float = 0.01,
        max_iter: int = 1000,
        tol: float = 1e-6,
        batch_size: int | None = None,  # None = batch GD
        random_state: int | None = None,
    ):
        self.penalty = penalty
        self.C = C
        self.l1_ratio = l1_ratio
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol
        self.batch_size = batch_size
        self.random_state = random_state

    def fit(self, X, y) -> "LogisticRegressionScratch":
        # TODO(Orang 3): set self.classes_, self.coef_, self.intercept_, self.history_
        raise NotImplementedError

    def predict_proba(self, X) -> np.ndarray:
        self._check_is_fitted()
        raise NotImplementedError

    def predict(self, X) -> np.ndarray:
        self._check_is_fitted()
        raise NotImplementedError
