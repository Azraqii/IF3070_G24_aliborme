import numpy as np
import pandas as pd
import pytest
from sklearn.naive_bayes import CategoricalNB, GaussianNB

from src.models.base import NotFittedError
from src.models.naive_bayes import NaiveBayesScratch


@pytest.fixture
def toy_numeric():
    rng = np.random.default_rng(0)
    n = 300
    y = rng.integers(0, 2, n)
    X = pd.DataFrame({
        'a': rng.normal(y * 2.0, 1.0),
        'b': rng.normal(-y * 1.5, 2.0),
        'c': rng.normal(0, 1, n),
    })
    return X, y


def test_not_fitted_raises():
    with pytest.raises(NotFittedError):
        NaiveBayesScratch().predict(np.zeros((2, 2)))


def test_matches_sklearn_gaussian(toy_numeric):
    X, y = toy_numeric
    ours = NaiveBayesScratch().fit(X, y)
    ref = GaussianNB().fit(X, y)
    np.testing.assert_allclose(ours.predict_proba(X), ref.predict_proba(X), atol=1e-9)
    assert (ours.predict(X) == ref.predict(X)).all()


def test_matches_sklearn_categorical():
    rng = np.random.default_rng(1)
    X = rng.integers(0, 4, size=(400, 4)).astype(float)
    y = ((X[:, 0] + rng.integers(0, 2, 400)) > 2).astype(int)
    ours = NaiveBayesScratch(categorical_features=[0, 1, 2, 3], alpha=1.0).fit(X, y)
    ref = CategoricalNB(alpha=1.0).fit(X.astype(int), y)
    np.testing.assert_allclose(ours.predict_proba(X), ref.predict_proba(X.astype(int)), atol=1e-9)


def test_proba_rows_sum_to_one_and_order_follows_classes(toy_numeric):
    X, y = toy_numeric
    m = NaiveBayesScratch().fit(X, y)
    p = m.predict_proba(X)
    assert p.shape == (len(X), 2)
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
    assert (m.classes_[p.argmax(axis=1)] == m.predict(X)).all()


def test_nan_is_skipped(toy_numeric):
    X, y = toy_numeric
    m = NaiveBayesScratch().fit(X, y)
    X2 = X.copy()
    X2.iloc[0, 0] = np.nan
    assert np.isfinite(m.predict_proba(X2)).all()


def test_save_load_roundtrip(tmp_path, toy_numeric):
    X, y = toy_numeric
    m = NaiveBayesScratch().fit(X, y)
    path = m.save(tmp_path / 'nb.pkl')
    loaded = NaiveBayesScratch.load(path)
    np.testing.assert_array_equal(m.predict_proba(X), loaded.predict_proba(X))


def test_clone_has_same_params_and_is_unfitted():
    m = NaiveBayesScratch(alpha=0.5, var_smoothing=1e-6)
    c = m.clone()
    assert c.get_params() == m.get_params()
    assert not c.is_fitted