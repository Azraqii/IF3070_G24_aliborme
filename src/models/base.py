"""Base class untuk semua model from scratch.

Kontrak (WAJIB diikuti semua model biar bisa masuk validation harness):

1. Semua hyperparameter jadi argumen `__init__` dan disimpan dengan nama
   yang SAMA persis (`self.max_depth = max_depth`). Ini yang dipakai
   `get_params()` dan `clone()`.
2. Atribut hasil training diberi akhiran underscore (`self.tree_`,
   `self.coef_`, `self.classes_`). Jangan bikin atribut ber-underscore di
   `__init__`.
3. `fit(X, y)` mengembalikan `self`.
4. `predict(X)` mengembalikan `np.ndarray` 1 dimensi.
5. Classifier yang bisa ngeluarin probabilitas meng-override
   `predict_proba(X)` -> array (n_samples, n_classes), urutan kolom sesuai
   `self.classes_`.
6. `__init__` tidak boleh melakukan komputasi berat atau baca data.

Konvensi ini sengaja disamakan dengan scikit-learn supaya model scratch dan
model sklearn bisa dimasukkan ke fungsi perbandingan yang sama.

Hanya NumPy (dan library hitungan sejenis) yang boleh dipakai di dalam
implementasi model from scratch, sesuai spesifikasi.
"""
from __future__ import annotations

import inspect
import pickle
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np


class NotFittedError(RuntimeError):
    """Dilempar kalau predict dipanggil sebelum fit."""


class BaseModel(ABC):
    """Kelas dasar: get/set params, clone, save/load, cek fitted."""

    # ------------------------------------------------------------------ #
    # Hyperparameter
    # ------------------------------------------------------------------ #
    @classmethod
    def _param_names(cls) -> list[str]:
        sig = inspect.signature(cls.__init__)
        return [
            name
            for name, p in sig.parameters.items()
            if name != "self" and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
        ]

    def get_params(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self._param_names()}

    def set_params(self, **params: Any) -> "BaseModel":
        valid = set(self._param_names())
        for key, value in params.items():
            if key not in valid:
                raise ValueError(
                    f"Parameter '{key}' tidak dikenal untuk {type(self).__name__}. "
                    f"Yang valid: {sorted(valid)}"
                )
            setattr(self, key, value)
        return self

    def clone(self) -> "BaseModel":
        """Model baru dengan hyperparameter sama, belum di-fit."""
        return type(self)(**self.get_params())

    def __repr__(self) -> str:
        params = ", ".join(f"{k}={v!r}" for k, v in self.get_params().items())
        return f"{type(self).__name__}({params})"

    # ------------------------------------------------------------------ #
    # Training / inference
    # ------------------------------------------------------------------ #
    @abstractmethod
    def fit(self, X, y) -> "BaseModel":
        ...

    @abstractmethod
    def predict(self, X) -> np.ndarray:
        ...

    @property
    def is_fitted(self) -> bool:
        return any(
            k.endswith("_") and not k.startswith("_") for k in vars(self)
        )

    def _check_is_fitted(self) -> None:
        if not self.is_fitted:
            raise NotFittedError(
                f"{type(self).__name__} belum di-fit. Panggil fit() dulu."
            )

    # ------------------------------------------------------------------ #
    # Save / load (spek poin 6)
    # ------------------------------------------------------------------ #
    def save(self, path: str | Path) -> Path:
        """Simpan model (hyperparameter + atribut hasil training) ke pickle."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "class": f"{type(self).__module__}.{type(self).__qualname__}",
            "state": self.__dict__,
        }
        with open(path, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "BaseModel":
        """Load model. Panggil dari kelas yang sesuai, misal `NaiveBayesScratch.load(p)`."""
        with open(path, "rb") as f:
            payload = pickle.load(f)
        expected = f"{cls.__module__}.{cls.__qualname__}"
        if cls is not BaseModel and payload["class"] != expected:
            raise TypeError(
                f"File berisi {payload['class']}, bukan {expected}."
            )
        obj = cls.__new__(cls)
        obj.__dict__.update(payload["state"])
        return obj


class BaseClassifier(BaseModel):
    """Dasar classifier. `score` = accuracy."""

    _estimator_type = "classifier"

    def predict_proba(self, X) -> np.ndarray:
        raise NotImplementedError(
            f"{type(self).__name__} belum mengimplementasikan predict_proba."
        )

    def score(self, X, y) -> float:
        from src.evaluation.metrics import accuracy_score

        return accuracy_score(y, self.predict(X))


class BaseRegressor(BaseModel):
    """Dasar regressor. `score` = R^2."""

    _estimator_type = "regressor"

    def score(self, X, y) -> float:
        from src.evaluation.metrics import r2_score

        return r2_score(y, self.predict(X))


def to_numpy(X) -> np.ndarray:
    """Ubah DataFrame/Series/list ke np.ndarray tanpa nyentuh isinya.

    Catatan: C4.5 dan Naive Bayes mungkin butuh info tipe kolom
    (numerik vs kategorikal). Kalau begitu, jangan pakai helper ini di
    awal `fit`; baca dtype dari DataFrame dulu.
    """
    if hasattr(X, "to_numpy"):
        return X.to_numpy()
    return np.asarray(X)
