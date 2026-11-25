"""Linear Regression from scratch (task regresi rating pemain).

PIC: Orang 5 (G-01 core GD, G-02 L2 & L1, G-03 normal equation,
G-04 save/load + banding sklearn + plot, bonus optimizer).

Syarat spek (Cakupan poin 5):
- training pakai gradient descent (batch atau mini-batch)
- normal equation boleh sebagai pembanding
- regularisasi L2 dan L1, bias/intercept TIDAK ikut diregularisasi
- fitur numerik distandarisasi sebelum training
- banding dengan LinearRegression, Ridge, Lasso: MAE, RMSE, R^2 + plot
"""
from __future__ import annotations

import numpy as np

from src.models.base import BaseRegressor


class LinearRegressionScratch(BaseRegressor):
    def __init__(
        self,
        penalty: str | None = None,  # None | "l1" | "l2"
        alpha: float = 0.0,
        solver: str = "gd",  # "gd" | "normal"
        learning_rate: float = 0.01,
        max_iter: int = 1000,
        tol: float = 1e-6,
        batch_size: int | None = None,  # None = batch GD
        random_state: int | None = None,
    ):
        self.penalty = penalty
        self.alpha = alpha
        self.solver = solver
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol
        self.batch_size = batch_size
        self.random_state = random_state

    def fit(self, X, y) -> "LinearRegressionScratch":
        # TODO(Orang 5): set self.coef_, self.intercept_, self.loss_history_
        raise NotImplementedError

    def predict(self, X) -> np.ndarray:
        self._check_is_fitted()
        raise NotImplementedError
