"""Tabel dan grafik perbandingan from scratch vs scikit-learn.

Contoh (klasifikasi, CV):
    from sklearn.naive_bayes import GaussianNB
    table = compare_cv(
        {"NB scratch": NaiveBayesScratch(), "NB sklearn": GaussianNB()},
        X_train, y_train,
        cv=StratifiedKFold(5), metrics=CLASSIFICATION_METRICS,
        preprocessor=pipeline,
    )
    plot_comparison(table, metrics=["f1", "roc_auc"], save_path=FIGURE_DIR / "nb_compare.png")

Contoh (holdout):
    table = compare_holdout(models, X_tr, y_tr, X_val, y_val, REGRESSION_METRICS)
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from src.evaluation.metrics import Metric
from src.evaluation.validation import KFold, cross_validate, fit_and_evaluate


def compare_cv(
    models: Mapping[str, object],
    X,
    y,
    cv: KFold,
    metrics: Mapping[str, Metric],
    preprocessor=None,
    sampler=None,
):
    """Satu baris per model, kolom `<metric>_mean` dan `<metric>_std`."""
    import pandas as pd

    rows = {}
    for name, model in models.items():
        res = cross_validate(model, X, y, cv=cv, metrics=metrics, preprocessor=preprocessor, sampler=sampler)
        row = {}
        for k, v in res.scores.items():
            row[f"{k}_mean"] = float(np.nanmean(v))
            row[f"{k}_std"] = float(np.nanstd(v))
        rows[name] = row
    return pd.DataFrame(rows).T


def compare_holdout(
    models: Mapping[str, object],
    X_train,
    y_train,
    X_val,
    y_val,
    metrics: Mapping[str, Metric],
    preprocessor=None,
    sampler=None,
):
    """Satu baris per model, satu kolom per metric (+ waktu fit/predict)."""
    import pandas as pd

    rows = {}
    for name, model in models.items():
        scores, _, _ = fit_and_evaluate(
            model, X_train, y_train, X_val, y_val, metrics, preprocessor, sampler
        )
        rows[name] = scores
    return pd.DataFrame(rows).T


def plot_comparison(
    table,
    metrics: Sequence[str],
    title: str | None = None,
    save_path: str | Path | None = None,
):
    """Bar chart per metric. Error bar dipakai kalau tabelnya hasil compare_cv."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(metrics), figsize=(4.5 * len(metrics), 4), squeeze=False)
    names = list(table.index)
    x = np.arange(len(names))
    for ax, m in zip(axes[0], metrics):
        if f"{m}_mean" in table.columns:
            vals, err = table[f"{m}_mean"].to_numpy(), table[f"{m}_std"].to_numpy()
        else:
            vals, err = table[m].to_numpy(), None
        ax.bar(x, vals, yerr=err, capsize=4, color="#4C72B0")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=20, ha="right")
        ax.set_title(m)
        for xi, v in zip(x, vals):
            ax.text(xi, v, f"{v:.4f}", ha="center", va="bottom", fontsize=8)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_confusion_matrix(cm, labels, title: str = "Confusion matrix", save_path=None):
    import matplotlib.pyplot as plt

    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Asli")
    thresh = cm.max() / 2 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    ax.set_title(title)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
