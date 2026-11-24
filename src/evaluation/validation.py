"""Validation harness: split, k-fold, dan cross-validation tanpa leakage.

Prinsip utama (sesuai spek): preprocessing train dan test TERPISAH.
Di setiap fold, preprocessor di-`fit` HANYA di data train fold itu, lalu
dipakai untuk `transform` data validasinya. Resampling (oversampling /
undersampling untuk imbalance) juga hanya dijalankan di train fold.

Model yang dimasukkan boleh model from scratch (turunan BaseModel) maupun
model scikit-learn, karena keduanya punya fit/predict/predict_proba.

Contoh:
    from src.evaluation.validation import StratifiedKFold, cross_validate
    from src.evaluation.metrics import CLASSIFICATION_METRICS

    res = cross_validate(
        model=NaiveBayesScratch(),
        X=X_train, y=y_train,
        cv=StratifiedKFold(n_splits=5, random_state=42),
        metrics=CLASSIFICATION_METRICS,
        preprocessor=MyPipeline(),      # opsional, punya fit/transform
        sampler=MyOversampler(),        # opsional, punya fit_resample
    )
    res.summary()      # DataFrame mean & std per metric
    res.oof_proba      # probabilitas out-of-fold, buat tuning threshold
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Iterator, Mapping

import numpy as np

from src.config import SEED
from src.evaluation.metrics import Metric


# ====================================================================== #
# Helper indexing (numpy & pandas)
# ====================================================================== #
def _n_samples(X) -> int:
    return X.shape[0] if hasattr(X, "shape") else len(X)


def _take(X, idx: np.ndarray):
    if hasattr(X, "iloc"):
        return X.iloc[idx]
    return np.asarray(X)[idx]


def _labels(y) -> np.ndarray:
    return y.to_numpy() if hasattr(y, "to_numpy") else np.asarray(y)


# ====================================================================== #
# Splitter
# ====================================================================== #
def train_test_split(
    X,
    y,
    test_size: float = 0.2,
    stratify: bool = False,
    shuffle: bool = True,
    random_state: int | None = SEED,
):
    """Return X_train, X_test, y_train, y_test. Index pandas dipertahankan."""
    n = _n_samples(X)
    if not 0 < test_size < 1:
        raise ValueError("test_size harus di antara 0 dan 1")
    rng = np.random.default_rng(random_state)

    if stratify:
        y_arr = _labels(y)
        test_idx = []
        for cls in np.unique(y_arr):
            cls_idx = np.flatnonzero(y_arr == cls)
            if shuffle:
                rng.shuffle(cls_idx)
            n_test = int(round(len(cls_idx) * test_size))
            test_idx.append(cls_idx[:n_test])
        test_idx = np.sort(np.concatenate(test_idx))
        mask = np.ones(n, dtype=bool)
        mask[test_idx] = False
        train_idx = np.flatnonzero(mask)
        if shuffle:
            rng.shuffle(train_idx)
            rng.shuffle(test_idx)
    else:
        idx = np.arange(n)
        if shuffle:
            rng.shuffle(idx)
        n_test = int(round(n * test_size))
        test_idx, train_idx = idx[:n_test], idx[n_test:]

    return _take(X, train_idx), _take(X, test_idx), _take(y, train_idx), _take(y, test_idx)


class KFold:
    def __init__(self, n_splits: int = 5, shuffle: bool = True, random_state: int | None = SEED):
        if n_splits < 2:
            raise ValueError("n_splits minimal 2")
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def split(self, X, y=None) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        n = _n_samples(X)
        idx = np.arange(n)
        if self.shuffle:
            np.random.default_rng(self.random_state).shuffle(idx)
        for val_idx in np.array_split(idx, self.n_splits):
            train_idx = np.setdiff1d(idx, val_idx, assume_unique=True)
            yield train_idx, np.sort(val_idx)

    def get_n_splits(self) -> int:
        return self.n_splits


class StratifiedKFold(KFold):
    """Proporsi kelas tiap fold ≈ proporsi kelas keseluruhan."""

    def split(self, X, y) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        y_arr = _labels(y)
        n = len(y_arr)
        rng = np.random.default_rng(self.random_state)
        folds: list[list[np.ndarray]] = [[] for _ in range(self.n_splits)]
        for cls in np.unique(y_arr):
            cls_idx = np.flatnonzero(y_arr == cls)
            if len(cls_idx) < self.n_splits:
                raise ValueError(
                    f"Kelas {cls!r} cuma punya {len(cls_idx)} sampel, "
                    f"kurang dari n_splits={self.n_splits}"
                )
            if self.shuffle:
                rng.shuffle(cls_idx)
            # geser titik mulai per kelas biar fold sisa nggak numpuk di fold awal
            chunks = np.array_split(cls_idx, self.n_splits)
            offset = int(rng.integers(self.n_splits)) if self.shuffle else 0
            for i, chunk in enumerate(chunks):
                folds[(i + offset) % self.n_splits].append(chunk)
        all_idx = np.arange(n)
        for parts in folds:
            val_idx = np.sort(np.concatenate(parts))
            train_idx = np.setdiff1d(all_idx, val_idx, assume_unique=True)
            yield train_idx, val_idx


# ====================================================================== #
# Satu kali fit-evaluate (dipakai CV dan holdout)
# ====================================================================== #
def _fit_preprocess(preprocessor, sampler, X_tr, y_tr, X_val):
    prep = None
    if preprocessor is not None:
        prep = copy.deepcopy(preprocessor)
        if hasattr(prep, "fit_transform"):
            try:
                X_tr = prep.fit_transform(X_tr, y_tr)
            except TypeError:
                X_tr = prep.fit_transform(X_tr)
        else:
            prep.fit(X_tr, y_tr)
            X_tr = prep.transform(X_tr)
        X_val = prep.transform(X_val)
    if sampler is not None:
        X_tr, y_tr = copy.deepcopy(sampler).fit_resample(X_tr, y_tr)
    return prep, X_tr, y_tr, X_val


def _score_all(metrics: Mapping[str, Metric], model, X_val, y_val, y_pred, proba):
    out = {}
    for name, m in metrics.items():
        if isinstance(m, Metric) and m.needs_proba:
            out[name] = m(y_val, proba) if proba is not None else np.nan
        else:
            out[name] = m(y_val, y_pred)
    return out


def _positive_proba(model, X_val):
    """Probabilitas kelas positif (kolom terakhir), None kalau tidak ada."""
    if not hasattr(model, "predict_proba"):
        return None
    try:
        p = np.asarray(model.predict_proba(X_val))
    except NotImplementedError:
        return None
    return p[:, -1] if p.ndim == 2 else p


def fit_and_evaluate(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    metrics: Mapping[str, Metric],
    preprocessor=None,
    sampler=None,
):
    """Holdout: fit di train, evaluasi di val. Return (scores, fitted_model, fitted_prep)."""
    model = copy.deepcopy(model)
    prep, X_tr, y_tr, X_v = _fit_preprocess(preprocessor, sampler, X_train, y_train, X_val)
    t0 = time.perf_counter()
    model.fit(X_tr, y_tr)
    fit_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    y_pred = np.asarray(model.predict(X_v))
    pred_time = time.perf_counter() - t0
    proba = _positive_proba(model, X_v) if any(
        isinstance(m, Metric) and m.needs_proba for m in metrics.values()
    ) else None
    scores = _score_all(metrics, model, X_v, y_val, y_pred, proba)
    scores["fit_time"] = fit_time
    scores["predict_time"] = pred_time
    return scores, model, prep


# ====================================================================== #
# Cross-validation
# ====================================================================== #
@dataclass
class CVResult:
    scores: dict[str, np.ndarray]
    oof_pred: np.ndarray
    oof_proba: np.ndarray | None
    models: list = field(default_factory=list)

    def summary(self):
        import pandas as pd

        rows = {k: {"mean": float(np.nanmean(v)), "std": float(np.nanstd(v))} for k, v in self.scores.items()}
        return pd.DataFrame(rows).T

    def mean(self, metric: str) -> float:
        return float(np.nanmean(self.scores[metric]))


def cross_validate(
    model,
    X,
    y,
    cv: KFold | None = None,
    metrics: Mapping[str, Metric] | None = None,
    preprocessor=None,
    sampler=None,
    return_models: bool = False,
    verbose: bool = False,
) -> CVResult:
    """K-fold CV tanpa leakage. `model` tidak diubah (di-copy per fold)."""
    if metrics is None:
        raise ValueError("metrics wajib diisi, misal CLASSIFICATION_METRICS")
    cv = cv or KFold(n_splits=5)
    n = _n_samples(X)
    y_arr = _labels(y)
    oof_pred = np.empty(n, dtype=object)
    oof_proba = np.full(n, np.nan)
    has_proba = False
    collected: dict[str, list[float]] = {}
    models = []

    for fold, (tr_idx, val_idx) in enumerate(cv.split(X, y)):
        X_tr, X_val = _take(X, tr_idx), _take(X, val_idx)
        y_tr, y_val = _take(y, tr_idx), _take(y, val_idx)
        # selalu ambil proba kalau ada, buat oof_proba
        fold_model = copy.deepcopy(model)
        prep, X_tr_p, y_tr_p, X_val_p = _fit_preprocess(preprocessor, sampler, X_tr, y_tr, X_val)
        t0 = time.perf_counter()
        fold_model.fit(X_tr_p, y_tr_p)
        fit_time = time.perf_counter() - t0
        t0 = time.perf_counter()
        y_pred = np.asarray(fold_model.predict(X_val_p))
        pred_time = time.perf_counter() - t0
        proba = _positive_proba(fold_model, X_val_p)

        scores = _score_all(metrics, fold_model, X_val_p, y_val, y_pred, proba)
        scores["fit_time"] = fit_time
        scores["predict_time"] = pred_time
        for k, v in scores.items():
            collected.setdefault(k, []).append(v)

        oof_pred[val_idx] = y_pred
        if proba is not None:
            oof_proba[val_idx] = proba
            has_proba = True
        if return_models:
            models.append((fold_model, prep))
        if verbose:
            msg = ", ".join(f"{k}={v:.4f}" for k, v in scores.items())
            print(f"[fold {fold + 1}] {msg}")

    try:
        oof_pred = oof_pred.astype(y_arr.dtype)
    except (TypeError, ValueError):
        pass
    return CVResult(
        scores={k: np.asarray(v, dtype=float) for k, v in collected.items()},
        oof_pred=oof_pred,
        oof_proba=oof_proba if has_proba else None,
        models=models,
    )
