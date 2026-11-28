import numpy as np
import pandas as pd
import pytest

from src.models.base import NotFittedError
from src.models.dtl_c45 import C45DecisionTree, entropy


@pytest.fixture
def toy():
    rng = np.random.default_rng(42)
    n = 400
    X = pd.DataFrame({
        'panjang_url': rng.normal(50, 15, n),
        'alamat_ip': rng.integers(0, 2, n).astype(float),
        'tld': rng.choice(['com', 'id', 'xyz'], n),
    })
    y = ((X['panjang_url'] > 55) | (X['tld'] == 'xyz')).astype(int).to_numpy()
    return X, y


def test_entropy_known_values():
    assert entropy(np.array([5.0, 5.0])) == pytest.approx(1.0)
    assert entropy(np.array([10.0, 0.0])) == pytest.approx(0.0)
    assert entropy(np.array([9.0, 5.0])) == pytest.approx(0.940, abs=1e-3)  # contoh PlayTennis


def test_numeric_threshold_is_midpoint():
    X = pd.DataFrame({'x': [1.0, 2.0, 3.0, 10.0, 11.0, 12.0]})
    y = np.array([0, 0, 0, 1, 1, 1])
    m = C45DecisionTree(pruning=None, laplace=0).fit(X, y)
    assert m.tree_.threshold == pytest.approx(6.5)
    assert (m.predict(X) == y).all()


def test_categorical_detection_and_split(toy):
    X, y = toy
    m = C45DecisionTree().fit(X, y)
    assert set(m.cat_cols_) == {'alamat_ip', 'tld'}
    tld_nodes = [n for n in m.nodes() if not n.is_leaf and m.feature_names_[n.feature] == 'tld']
    assert tld_nodes and len(tld_nodes[0].children) == len(tld_nodes[0].values)


def test_nan_fit_and_predict(toy):
    X, y = toy
    X = X.mask(np.random.default_rng(0).random(X.shape) < 0.2)
    m = C45DecisionTree().fit(X, y)
    proba = m.predict_proba(X)
    assert not np.isnan(proba).any()
    assert np.allclose(proba.sum(1), 1)
    all_nan = pd.DataFrame([[np.nan] * 3], columns=X.columns)
    assert m.predict_proba(all_nan).sum() == pytest.approx(1.0)


def test_fractional_weights_preserved(toy):
    X, y = toy
    X = X.mask(np.random.default_rng(1).random(X.shape) < 0.2)
    m = C45DecisionTree(pruning=None).fit(X, y)
    for node in m.nodes():
        if not node.is_leaf:
            assert sum(c.dist.sum() for c in node.children) == pytest.approx(node.dist.sum())


def test_unseen_category_uses_parent_distribution(toy):
    X, y = toy
    m = C45DecisionTree().fit(X, y)
    X_new = X.head(3).copy()
    X_new['tld'] = 'zzz'
    proba = m.predict_proba(X_new)
    assert np.allclose(proba.sum(1), 1)


def test_pre_and_post_pruning_shrink_tree(toy):
    X, y = toy
    y = np.where(np.random.default_rng(2).random(len(y)) < 0.15, 1 - y, y)  # label noise
    full = C45DecisionTree(pruning=None).fit(X, y)
    assert C45DecisionTree(pruning="pessimistic", cf=0.05).fit(X, y).get_n_leaves() < full.get_n_leaves()
    assert C45DecisionTree(max_depth=2).fit(X, y).get_depth() <= 2


def test_proba_not_hard_labels(toy):
    X, y = toy
    phishing_proba = C45DecisionTree().fit(X, y).predict_proba(X)[:, 1]
    assert ((phishing_proba > 0) & (phishing_proba < 1)).all()


def test_save_load_identical(toy, tmp_path):
    X, y = toy
    m = C45DecisionTree().fit(X, y)
    path = tmp_path / 'dtl.pkl'
    m.save(path)
    assert np.array_equal(m.predict_proba(X), C45DecisionTree.load(path).predict_proba(X))


def test_plot_tree_writes_file(toy, tmp_path):
    X, y = toy
    out = C45DecisionTree().fit(X, y).plot_tree(tmp_path / 'tree.png', top_n=2)
    assert out.exists() and out.stat().st_size > 0


def test_no_sklearn_in_model_module():
    import src.models.dtl_c45 as mod
    imports = [ln for ln in open(mod.__file__) if ln.startswith(('import ', 'from '))]
    assert not any('sklearn' in ln for ln in imports)


def test_harness_contract(toy):
    X, y = toy
    model = C45DecisionTree(max_depth=3)
    with pytest.raises(NotFittedError):
        model.predict(X)
    assert model.clone().get_params() == model.get_params()
    assert model.fit(X, y) is model
    assert model.predict(X).ndim == 1
    with pytest.raises(ValueError):
        C45DecisionTree(pruning="reduced_error").fit(X, y)
