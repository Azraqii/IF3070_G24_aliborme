import numpy as np
import pandas as pd

from src.models import BaggedC45


def test_bagging_fit_proba_saveload(tmp_path):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 6)), columns=list("abcdef"))
    y = (X.a + X.b > 0).astype(int).to_numpy()
    m = BaggedC45(n_estimators=5, max_features=0.5).fit(X, y)
    p = m.predict_proba(X)
    assert p.shape == (200, 2) and np.allclose(p.sum(1), 1)
    assert (m.predict(X) == y).mean() > 0.8
    assert np.array_equal(BaggedC45.load(m.save(tmp_path / "b.pkl")).predict_proba(X), p)
