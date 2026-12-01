"""Logistic Regression biner from scratch (NumPy).

PIC: Orang 3. Batch/mini-batch gradient descent untuk logistic loss + L2;
proximal (soft-threshold) untuk L1 dan Elastic Net. Intercept tidak dipenalti.
Objective: mean(logaddexp(0, (1-2*y)*z)) + lambda *
           (l1_ratio*||w||_1 + (1-l1_ratio)/2*||w||_2^2), lambda=1/(C*n).
Skala ini mengikuti objective LogisticRegression sklearn tanpa sample weight.
Referensi: https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression
Proximal gradient: Parikh & Boyd (2014), Proximal Algorithms, section 4.2:
https://web.stanford.edu/~boyd/papers/prox_algs.html
"""
from __future__ import annotations

from numbers import Integral, Real
import numpy as np
from src.models.base import BaseClassifier, to_numpy


class LogisticRegressionScratch(BaseClassifier):
    def __init__(self, penalty: str | None = None, C: float = 1.0,
                 l1_ratio: float = 0.5, learning_rate: float = 0.01,
                 max_iter: int = 1000, tol: float = 1e-6,
                 batch_size: int | None = None, random_state: int | None = None):
        self.penalty = penalty
        self.C = C
        self.l1_ratio = l1_ratio
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol
        self.batch_size = batch_size
        self.random_state = random_state

    @staticmethod
    def _sigmoid(z):
        z = np.asarray(z, dtype=float)
        out = np.empty_like(z)
        mask = z >= 0
        out[mask] = 1.0 / (1.0 + np.exp(-z[mask]))
        ez = np.exp(z[~mask])
        out[~mask] = ez / (1.0 + ez)
        return out

    @staticmethod
    def _matrix(X, allow_empty=False):
        X = np.asarray(to_numpy(X), dtype=float)
        if X.ndim != 2 or not X.shape[1] or (not allow_empty and not X.shape[0]):
            raise ValueError('X harus matriks 2D yang tidak kosong.')
        if not np.isfinite(X).all():
            raise ValueError('X harus finite. Jalankan imputasi sebelum training/prediksi.')
        return X

    @staticmethod
    def _smooth_gradient(X, y, w, b, l2):
        error = LogisticRegressionScratch._sigmoid(X @ w + b) - y
        return X.T @ error / len(X) + l2 * w, float(error.mean())

    @staticmethod
    def _loss(X, y, w, b, l1, l2):
        logits = X @ w + b
        bce = np.logaddexp(0.0, (1 - 2 * y) * logits).mean()
        penalty = (l1 * np.abs(w).sum() if l1 else 0.0)
        penalty += 0.5 * l2 * (w @ w) if l2 else 0.0
        return float(bce + penalty)

    def _objective(self, X, y, w, b):
        return self._loss(X, y, w, b, self.l1_strength_, self.l2_strength_)

    def _validate_params(self):
        if self.penalty not in (None, "l1", "l2", "elasticnet"):
            raise ValueError("penalty harus None, l1, l2, atau elasticnet.")
        for name in ("C", "learning_rate", "l1_ratio", "tol"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
                raise ValueError(f"{name} harus bilangan real finite.")
        if self.C <= 0 or self.learning_rate <= 0 or self.tol < 0:
            raise ValueError("C dan learning_rate harus > 0, tol harus >= 0.")
        if not 0 <= self.l1_ratio <= 1:
            raise ValueError("l1_ratio harus di [0, 1].")
        for name in ("max_iter", "batch_size", "random_state"):
            value = getattr(self, name)
            if value is None and name != "max_iter":
                continue
            minimum = 0 if name == "random_state" else 1
            if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f"{name} harus integer >= {minimum}.")

    def fit(self, X, y) -> "LogisticRegressionScratch":
        self._validate_params()
        X = np.ascontiguousarray(self._matrix(X))
        y = np.asarray(to_numpy(y))
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y harus 1D dengan panjang sama dengan X.")
        if y.dtype.kind not in "biufSUO" or any(
            not isinstance(label, (str, bytes, bool, Real)) or
            (isinstance(label, Real) and not np.isfinite(label))
            for label in y.tolist()
        ):
            raise ValueError("Label y harus berupa teks atau bilangan finite.")
        try:
            classes = np.unique(y)
        except TypeError as exc:
            raise ValueError("Tipe label y harus dapat diurutkan.") from exc
        if len(classes) != 2:
            raise ValueError("Model ini membutuhkan tepat dua kelas.")
        target = (y == classes[1]).astype(float)
        n, d = X.shape
        ratio = {"l1": 1.0, "elasticnet": self.l1_ratio}.get(self.penalty, 0.0)
        strength = 0.0 if self.penalty is None else (1.0 / n) / self.C
        if not np.isfinite(strength):
            raise ValueError("C terlalu kecil untuk skala regularisasi.")
        l1, l2 = strength * ratio, strength * (1 - ratio)
        size = n if self.batch_size is None else min(self.batch_size, n)
        rng = np.random.default_rng(self.random_state)
        step = self.learning_rate
        if size == n:
            # Batas Lipschitz gradien smooth, termasuk kolom intercept.
            augmented = np.column_stack((X, np.ones(n))) / np.sqrt(n)
            gram = augmented.T @ augmented
            if not np.isfinite(gram).all():
                raise ValueError("Skala fitur terlalu besar. Lakukan standardisasi.")
            curvature = 0.25 * np.linalg.eigvalsh(gram)[-1] + l2
            step = min(step, 1.0 / curvature)

        w, b = np.zeros(d), 0.0
        losses = [self._loss(X, target, w, b, l1, l2)]
        converged = False
        for epoch in range(1, self.max_iter + 1):
            batches = [(X, target)]
            if size < n:
                order = rng.permutation(n)
                batches = ((X[idx], target[idx])
                           for idx in np.array_split(order, range(size, n, size)))
            for X_batch, y_batch in batches:
                grad_w, grad_b = self._smooth_gradient(X_batch, y_batch, w, b, l2)
                proposal = w - step * grad_w
                updated = np.sign(proposal) * np.maximum(np.abs(proposal) - step * l1, 0)
                delta = max(np.max(np.abs(updated - w)) / step, abs(grad_b))
                w, b = updated, b - step * grad_b
            loss = self._loss(X, target, w, b, l1, l2)
            if not np.isfinite(loss):
                raise ValueError("Training divergen. Periksa learning_rate dan scaling.")
            losses.append(loss)
            if size < n:
                # Cek kondisi stasioner objective penuh, bukan gradien batch terakhir.
                grad_w, grad_b = self._smooth_gradient(X, target, w, b, l2)
                residual = np.where(w == 0, np.maximum(np.abs(grad_w) - l1, 0),
                                    np.abs(grad_w + l1 * np.sign(w)))
                delta = max(residual.max(), abs(grad_b))
            if delta <= self.tol:
                converged = True
                break

        self.classes_ = classes
        self.n_features_in_ = d
        self.coef_ = w.reshape(1, -1)
        self.intercept_ = np.array([b])
        self.l1_strength_, self.l2_strength_ = l1, l2
        self.effective_learning_rate_ = step
        self.n_iter_, self.converged_, self.loss_ = epoch, converged, loss
        self.history_ = {"loss": np.asarray(losses)}
        return self

    def predict_proba(self, X) -> np.ndarray:
        self._check_is_fitted()
        X = self._matrix(X, allow_empty=True)
        if X.shape[1] != self.n_features_in_:
            raise ValueError('Jumlah fitur berbeda dari saat fit.')
        p = self._sigmoid(X @ self.coef_[0] + self.intercept_[0])
        return np.column_stack((1.0 - p, p))

    def predict(self, X) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
