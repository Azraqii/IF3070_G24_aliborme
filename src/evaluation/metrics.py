"""Metrics klasifikasi dan regresi, ditulis pakai NumPy saja.

Dipakai bareng oleh semua anggota supaya angka antar-model konsisten.
Hasilnya sudah dites sama dengan sklearn.metrics (lihat tests/).

Klasifikasi : confusion_matrix, accuracy, precision, recall, f1,
              roc_auc, log_loss, classification_report
Regresi     : mae, mse, rmse, r2
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


def _as_1d(a) -> np.ndarray:
    arr = a.to_numpy() if hasattr(a, "to_numpy") else np.asarray(a)
    return arr.ravel()


def _check_same_length(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    if y_true.shape[0] != y_pred.shape[0]:
        raise ValueError(
            f"Panjang y_true ({y_true.shape[0]}) != y_pred ({y_pred.shape[0]})"
        )


def _safe_div(num: float, den: float) -> float:
    # Sama dengan sklearn zero_division=0
    return float(num / den) if den != 0 else 0.0


# ====================================================================== #
# Klasifikasi
# ====================================================================== #
def confusion_matrix(y_true, y_pred, labels=None) -> np.ndarray:
    """Baris = label asli, kolom = prediksi (sama dengan sklearn)."""
    y_true, y_pred = _as_1d(y_true), _as_1d(y_pred)
    _check_same_length(y_true, y_pred)
    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))
    labels = np.asarray(labels)
    idx = {lab: i for i, lab in enumerate(labels.tolist())}
    cm = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for t, p in zip(y_true.tolist(), y_pred.tolist()):
        if t in idx and p in idx:
            cm[idx[t], idx[p]] += 1
    return cm


def accuracy_score(y_true, y_pred) -> float:
    y_true, y_pred = _as_1d(y_true), _as_1d(y_pred)
    _check_same_length(y_true, y_pred)
    return float(np.mean(y_true == y_pred))


def _per_class_prf(y_true, y_pred, labels):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    tp = np.diag(cm).astype(float)
    pred_pos = cm.sum(axis=0).astype(float)
    true_pos = cm.sum(axis=1).astype(float)
    precision = np.array([_safe_div(a, b) for a, b in zip(tp, pred_pos)])
    recall = np.array([_safe_div(a, b) for a, b in zip(tp, true_pos)])
    f1 = np.array(
        [_safe_div(2 * p * r, p + r) for p, r in zip(precision, recall)]
    )
    return precision, recall, f1, true_pos


def _average(values: np.ndarray, support: np.ndarray, average: str) -> float:
    if average == "macro":
        return float(values.mean())
    if average == "weighted":
        return _safe_div(float((values * support).sum()), float(support.sum()))
    raise ValueError("average harus 'binary', 'macro', atau 'weighted'")


def _prf(y_true, y_pred, pos_label, average, which: int) -> float:
    y_true, y_pred = _as_1d(y_true), _as_1d(y_pred)
    if average == "binary":
        # selain pos_label dianggap negatif
        t = y_true == pos_label
        q = y_pred == pos_label
        tp = float(np.sum(t & q))
        prec = _safe_div(tp, float(np.sum(q)))
        rec = _safe_div(tp, float(np.sum(t)))
        f1 = _safe_div(2 * prec * rec, prec + rec)
        return (prec, rec, f1)[which]
    labels = np.unique(np.concatenate([y_true, y_pred]))
    p, r, f, support = _per_class_prf(y_true, y_pred, labels)
    return _average((p, r, f)[which], support, average)


def precision_score(y_true, y_pred, pos_label=1, average="binary") -> float:
    return _prf(y_true, y_pred, pos_label, average, 0)


def recall_score(y_true, y_pred, pos_label=1, average="binary") -> float:
    return _prf(y_true, y_pred, pos_label, average, 1)


def f1_score(y_true, y_pred, pos_label=1, average="binary") -> float:
    return _prf(y_true, y_pred, pos_label, average, 2)


def roc_auc_score(y_true, y_score, pos_label=1) -> float:
    """ROC-AUC biner via statistik Mann-Whitney U (rank dengan ties).

    `y_score` = probabilitas/score kelas positif. Kalau yang dikasih
    matriks (n, 2) dari predict_proba, kolom terakhir dipakai.
    """
    y_true = _as_1d(y_true)
    y_score = np.asarray(y_score, dtype=float)
    if y_score.ndim == 2:
        y_score = y_score[:, -1]
    _check_same_length(y_true, y_score)
    pos = y_true == pos_label
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC-AUC butuh minimal 1 sampel positif dan 1 negatif.")
    # average rank untuk nilai yang sama (ties)
    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    ranks = np.empty(len(y_score), dtype=float)
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    u = ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def log_loss(y_true, y_proba, labels=None, eps: float | None = None) -> float:
    """Cross-entropy. `y_proba` (n, n_classes) urut sesuai `labels`
    (default: label unik terurut, sama seperti `classes_`)."""
    y_true = _as_1d(y_true)
    p = np.asarray(y_proba, dtype=float)
    if p.ndim == 1:  # probabilitas kelas positif saja
        p = np.column_stack([1 - p, p])
    labels = np.unique(y_true) if labels is None else np.asarray(labels)
    if p.shape[1] != len(labels):
        raise ValueError("Jumlah kolom y_proba harus sama dengan jumlah label.")
    # clip seperti sklearn >=1.5: eps mesin float64, tanpa renormalisasi
    eps = np.finfo(p.dtype).eps if eps is None else eps
    p = np.clip(p, eps, 1 - eps)
    idx = {lab: i for i, lab in enumerate(labels.tolist())}
    cols = np.array([idx[t] for t in y_true.tolist()])
    return float(-np.mean(np.log(p[np.arange(len(y_true)), cols])))


def classification_report(y_true, y_pred, labels=None, digits: int = 4) -> str:
    y_true, y_pred = _as_1d(y_true), _as_1d(y_pred)
    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))
    p, r, f, s = _per_class_prf(y_true, y_pred, labels)
    w = max(12, max(len(str(l)) for l in labels) + 2)
    lines = [f"{'':>{w}} {'precision':>10} {'recall':>10} {'f1-score':>10} {'support':>10}"]
    for lab, pi, ri, fi, si in zip(labels, p, r, f, s):
        lines.append(f"{str(lab):>{w}} {pi:>10.{digits}f} {ri:>10.{digits}f} {fi:>10.{digits}f} {int(si):>10}")
    lines.append("")
    lines.append(f"{'accuracy':>{w}} {'':>10} {'':>10} {accuracy_score(y_true, y_pred):>10.{digits}f} {int(s.sum()):>10}")
    for avg in ("macro", "weighted"):
        lines.append(
            f"{avg + ' avg':>{w}} {_average(p, s, avg):>10.{digits}f} "
            f"{_average(r, s, avg):>10.{digits}f} {_average(f, s, avg):>10.{digits}f} {int(s.sum()):>10}"
        )
    return "\n".join(lines)


# ====================================================================== #
# Regresi
# ====================================================================== #
def mean_absolute_error(y_true, y_pred) -> float:
    y_true, y_pred = _as_1d(y_true).astype(float), _as_1d(y_pred).astype(float)
    _check_same_length(y_true, y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def mean_squared_error(y_true, y_pred) -> float:
    y_true, y_pred = _as_1d(y_true).astype(float), _as_1d(y_pred).astype(float)
    _check_same_length(y_true, y_pred)
    return float(np.mean((y_true - y_pred) ** 2))


def root_mean_squared_error(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def r2_score(y_true, y_pred) -> float:
    y_true, y_pred = _as_1d(y_true).astype(float), _as_1d(y_pred).astype(float)
    _check_same_length(y_true, y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    if ss_tot == 0:
        return 1.0 if ss_res == 0 else 0.0
    return float(1 - ss_res / ss_tot)


# ====================================================================== #
# Registry metric untuk harness
# ====================================================================== #
@dataclass(frozen=True)
class Metric:
    """Bungkus fungsi metric + info input apa yang dibutuhkan.

    needs_proba=True  -> dikasih output predict_proba (kolom kelas positif)
    greater_is_better -> dipakai buat milih model terbaik di tabel banding
    """

    fn: Callable
    needs_proba: bool = False
    greater_is_better: bool = True

    def __call__(self, y_true, y_out) -> float:
        return self.fn(y_true, y_out)


CLASSIFICATION_METRICS: dict[str, Metric] = {
    "accuracy": Metric(accuracy_score),
    "precision": Metric(precision_score),
    "recall": Metric(recall_score),
    "f1": Metric(f1_score),
    "f1_macro": Metric(lambda t, p: f1_score(t, p, average="macro")),
    "roc_auc": Metric(roc_auc_score, needs_proba=True),
}

REGRESSION_METRICS: dict[str, Metric] = {
    "mae": Metric(mean_absolute_error, greater_is_better=False),
    "rmse": Metric(root_mean_squared_error, greater_is_better=False),
    "r2": Metric(r2_score),
}
