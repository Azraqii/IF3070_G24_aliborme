"""Linear Regression from scratch (task regresi rating pemain).

PIC: Orang 5 (G-01 core GD, G-02 L2 & L1, G-03 normal equation,
G-04 save/load + banding sklearn + plot).

Referensi:
- Tim Pengajar IF3070, Linear Regression & Logistic Regression (Materi 11),
  IF3070 Dasar Inteligensi Artifisial, ITB, 2026.
  Dipake utk: hipotesis linear h(x) = theta^T x, cost function, solusi
  analitik (normal equation), gradient descent, sm metrik MAE/MSE/R^2
- A. Ng dan T. Ma, CS229 Lecture Notes, Stanford University, 2023, Bab 1.
  Dipake utk: rumus loss (MSE), gradien, dan update bobot di batch
  gradient descent (fit), sm rumus normal equation utk pembanding
- N. U. Maulidevi, Introduction to Data Science (Materi 08),
  IF3070 Dasar Inteligensi Artifisial, ITB, 2026.
  Dipake utk: konsep task regresi (label berupa variabel kontinu)
- T. Hastie, R. Tibshirani, J. Friedman, The Elements of Statistical
  Learning, edisi 2, Springer, 2009, Bab 3.4.
  Dipake utk: konsep regularisasi Ridge (L2) dan Lasso (L1)
"""
from __future__ import annotations

import numpy as np

from src.models.base import BaseRegressor, to_numpy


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
        random_state: int | None = None,  #ga dipake, batch GD gaada unsur acaknya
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
        X = to_numpy(X).astype(float)
        y = to_numpy(y).astype(float)
        n_samples, n_features = X.shape

        #check parameter dulu, biar typo (kyk penalty="L2") gak dianggep gaada regularisasi
        if self.penalty not in (None, "l1", "l2"):
            raise ValueError("penalty hrs None, 'l1', atau 'l2'")
        if self.solver not in ("gd", "normal"):
            raise ValueError("solver hrs 'gd' atau 'normal'")
        #yg dibuat cm batch GD (semua data dipake tiap iterasi), minibatch blm ada
        if self.batch_size is not None:
            raise ValueError("batch_size blm didukung, pake batch_size=None (batch GD)")

        if self.solver == "normal":
            return self._fit_normal_equation(X, y)

        #mulainya dr bobot 0 semua
        self.coef_ = np.zeros(n_features)
        self.intercept_ = 0.0
        self.loss_history_ = []

        for i in range(self.max_iter):
            #1. tebak y pake bobot yg sekarang
            y_pred = X @ self.coef_ + self.intercept_
            error = y_pred - y

            #2. hitung lossnya (MSE bagi 2), simpen utk plot
            loss = np.mean(error ** 2) / 2
            if self.penalty == "l2":
                loss = loss + (self.alpha / 2) * np.sum(self.coef_ ** 2)
            elif self.penalty == "l1":
                loss = loss + self.alpha * np.sum(np.abs(self.coef_))
            self.loss_history_.append(loss)

            #3. hitung gradiennya (turunan loss terhadap w & b)
            grad_w = (X.T @ error) / n_samples
            grad_b = np.mean(error)

            #regularisasi cm ditambahin ke gradien w, bias ga ikut
            if self.penalty == "l2":
                grad_w = grad_w + self.alpha * self.coef_
            elif self.penalty == "l1":
                grad_w = grad_w + self.alpha * np.sign(self.coef_)

            #4. update bobot: geser ke arah yg bikin lossnya turun
            self.coef_ = self.coef_ - self.learning_rate * grad_w
            self.intercept_ = self.intercept_ - self.learning_rate * grad_b

            #5. stop kalo loss uda hampir gak berubah
            if i > 0 and abs(self.loss_history_[-2] - loss) < self.tol:
                break

        return self

    def _fit_normal_equation(self, X, y) -> "LinearRegressionScratch":
        #normal equation cm utk pembanding versi tanpa regularisasi
        if self.penalty is not None:
            raise ValueError("solver='normal' cm bisa dipake kalo penalty=None")

        #tambahin column isi 1 didepan, biar bias ikut keitung sbg theta[0]
        X_b = np.column_stack([np.ones(len(X)), X])

        #rumus aslinya: theta = (X^T X)^-1 X^T y
        #tp X^T X di data ini gak bisa diinvers (ada kolom yg infonya double),
        #jd pake pinv(X_b) @ y (pseudo-inverse), hasilnya sama tp lebi stabil
        theta = np.linalg.pinv(X_b) @ y

        self.intercept_ = theta[0]
        self.coef_ = theta[1:]

        #gaada iterasi, jd loss cm disimpen sekali (hasil akhir)
        error = X @ self.coef_ + self.intercept_ - y
        self.loss_history_ = [np.mean(error ** 2) / 2]
        return self

    def predict(self, X) -> np.ndarray:
        self._check_is_fitted()
        X = to_numpy(X).astype(float)
        return X @ self.coef_ + self.intercept_
