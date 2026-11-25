"""Sanity test harness. Jalankan dari root repo: `pytest -q`."""
import numpy as np
import pandas as pd
import pytest
from sklearn import metrics as skm
from sklearn.linear_model import LogisticRegression

from src.evaluation import (
    CLASSIFICATION_METRICS,
    REGRESSION_METRICS,
    KFold,
    StratifiedKFold,
    accuracy_score,
    compare_cv,
    confusion_matrix,
    cross_validate,
    f1_score,
    log_loss,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
    train_test_split,
)
from src.models.base import BaseClassifier, NotFittedError

RNG = np.random.default_rng(0)


# --------------------------------------------------------------------- #
# Metrics == sklearn
# --------------------------------------------------------------------- #
@pytest.mark.parametrize("seed", range(5))
def test_classification_metrics_match_sklearn(seed):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, 300)
    p = rng.integers(0, 2, 300)
    s = np.round(rng.random(300), 2)  # ada ties
    assert accuracy_score(y, p) == pytest.approx(skm.accuracy_score(y, p))
    assert precision_score(y, p) == pytest.approx(skm.precision_score(y, p))
    assert recall_score(y, p) == pytest.approx(skm.recall_score(y, p))
    assert f1_score(y, p) == pytest.approx(skm.f1_score(y, p))
    for avg in ("macro", "weighted"):
        assert f1_score(y, p, average=avg) == pytest.approx(skm.f1_score(y, p, average=avg))
    assert roc_auc_score(y, s) == pytest.approx(skm.roc_auc_score(y, s))
    assert log_loss(y, s) == pytest.approx(skm.log_loss(y, s))
    np.testing.assert_array_equal(confusion_matrix(y, p), skm.confusion_matrix(y, p))


def test_multiclass_and_string_labels():
    y = np.array(["a", "b", "c", "a", "b", "c", "a"])
    p = np.array(["a", "c", "c", "a", "b", "b", "b"])
    np.testing.assert_array_equal(confusion_matrix(y, p), skm.confusion_matrix(y, p))
    assert f1_score(y, p, average="macro") == pytest.approx(skm.f1_score(y, p, average="macro"))


def test_zero_division_is_zero():
    assert precision_score([0, 0, 1], [0, 0, 0]) == 0.0


@pytest.mark.parametrize("seed", range(5))
def test_regression_metrics_match_sklearn(seed):
    rng = np.random.default_rng(seed)
    y = rng.normal(70, 8, 200)
    p = y + rng.normal(0, 3, 200)
    assert mean_absolute_error(y, p) == pytest.approx(skm.mean_absolute_error(y, p))
    assert root_mean_squared_error(y, p) == pytest.approx(np.sqrt(skm.mean_squared_error(y, p)))
    assert r2_score(y, p) == pytest.approx(skm.r2_score(y, p))


# --------------------------------------------------------------------- #
# Splitter
# --------------------------------------------------------------------- #
def test_kfold_partitions_everything_once():
    X = np.zeros((103, 2))
    seen = np.concatenate([v for _, v in KFold(5).split(X)])
    assert sorted(seen.tolist()) == list(range(103))


def test_stratified_kfold_keeps_ratio():
    y = np.array([1] * 30 + [0] * 270)  # 10% positif, imbalanced
    X = np.zeros((300, 1))
    seen = []
    for tr, va in StratifiedKFold(5).split(X, y):
        assert len(np.intersect1d(tr, va)) == 0
        assert y[va].mean() == pytest.approx(0.1, abs=0.02)
        seen.append(va)
    assert sorted(np.concatenate(seen).tolist()) == list(range(300))


def test_train_test_split_stratified_and_pandas_index():
    df = pd.DataFrame({"a": range(200)}, index=range(1000, 1200))
    y = pd.Series([1] * 40 + [0] * 160, index=df.index)
    Xtr, Xte, ytr, yte = train_test_split(df, y, test_size=0.25, stratify=True)
    assert len(Xte) == 50 and yte.mean() == pytest.approx(0.2)
    assert set(Xtr.index).isdisjoint(Xte.index)
    assert (Xtr.index == ytr.index).all()


def test_split_is_reproducible():
    X = np.arange(100).reshape(-1, 1)
    a = train_test_split(X, X.ravel(), random_state=42)[1]
    b = train_test_split(X, X.ravel(), random_state=42)[1]
    np.testing.assert_array_equal(a, b)


# --------------------------------------------------------------------- #
# Base class & cross_validate
# --------------------------------------------------------------------- #
class MajorityClassifier(BaseClassifier):
    def __init__(self, smoothing: float = 0.0):
        self.smoothing = smoothing

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_, counts = np.unique(y, return_counts=True)
        self.prior_ = (counts + self.smoothing) / (counts.sum() + self.smoothing * len(counts))
        return self

    def predict_proba(self, X):
        self._check_is_fitted()
        return np.tile(self.prior_, (len(X), 1))

    def predict(self, X):
        self._check_is_fitted()
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def test_base_params_clone_and_save_load(tmp_path):
    m = MajorityClassifier(smoothing=1.0)
    assert m.get_params() == {"smoothing": 1.0}
    with pytest.raises(NotFittedError):
        m.predict(np.zeros((2, 1)))
    with pytest.raises(ValueError):
        m.set_params(tidak_ada=1)
    m.fit(np.zeros((5, 1)), [0, 0, 0, 1, 1])
    assert m.is_fitted and not m.clone().is_fitted
    path = m.save(tmp_path / "m.pkl")
    loaded = MajorityClassifier.load(path)
    np.testing.assert_array_equal(loaded.predict_proba(np.zeros((3, 1))), m.predict_proba(np.zeros((3, 1))))


class RecordingScaler:
    """Mencatat data apa saja yang dipakai buat fit -> buat cek leakage."""

    fitted_on = []

    def fit_transform(self, X, y=None):
        RecordingScaler.fitted_on.append(set(X.index))
        self.mean_ = X.mean()
        self.std_ = X.std().replace(0, 1)
        return (X - self.mean_) / self.std_

    def transform(self, X):
        return (X - self.mean_) / self.std_


def test_cross_validate_no_leakage_and_sklearn_compatible():
    n = 400
    X = pd.DataFrame(RNG.normal(size=(n, 3)), columns=list("abc"))
    y = pd.Series((X["a"] + 0.5 * X["b"] + RNG.normal(0, 0.5, n) > 0).astype(int))
    cv = StratifiedKFold(5)
    RecordingScaler.fitted_on = []
    res = cross_validate(
        LogisticRegression(), X, y, cv=cv,
        metrics=CLASSIFICATION_METRICS, preprocessor=RecordingScaler(),
    )
    # preprocessor tidak pernah melihat data validasi fold-nya
    for fitted, (_, va) in zip(RecordingScaler.fitted_on, cv.split(X, y)):
        assert fitted.isdisjoint(set(X.index[va]))
    assert res.mean("roc_auc") > 0.8
    assert res.oof_proba is not None and not np.isnan(res.oof_proba).any()
    assert set(res.summary().index) >= {"accuracy", "f1", "roc_auc", "fit_time"}


def test_compare_cv_scratch_vs_sklearn():
    X = pd.DataFrame(RNG.normal(size=(200, 2)), columns=["a", "b"])
    y = pd.Series((X["a"] > 0).astype(int))
    table = compare_cv(
        {"majority (scratch)": MajorityClassifier(), "logreg (sklearn)": LogisticRegression()},
        X, y, cv=StratifiedKFold(4), metrics=CLASSIFICATION_METRICS,
    )
    assert table.loc["logreg (sklearn)", "accuracy_mean"] > table.loc["majority (scratch)", "accuracy_mean"]


def test_regression_cv():
    from sklearn.linear_model import Ridge

    X = RNG.normal(size=(150, 4))
    y = X @ np.array([1.0, -2.0, 0.5, 0.0]) + RNG.normal(0, 0.1, 150)
    res = cross_validate(Ridge(), X, y, cv=KFold(5), metrics=REGRESSION_METRICS)
    assert res.mean("r2") > 0.95
    assert res.oof_proba is None
