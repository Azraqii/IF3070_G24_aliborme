import numpy as np
import pandas as pd

from src.models import SegmentedLinearRegression


def test_segmented_per_posisi(tmp_path):
    rng = np.random.default_rng(0)
    n = 600
    pos = rng.choice(["Kiper", "Bek Kanan", "Bek Kiri", "Penyerang Tengah"], n)
    a, b = rng.normal(size=n), rng.normal(size=n)
    w = {"Kiper": (5, 0), "Bek Kanan": (1, 2), "Bek Kiri": (1, 2), "Penyerang Tengah": (0, 4)}
    y = np.array([w[p][0] * ai + w[p][1] * bi for p, ai, bi in zip(pos, a, b)]) + 60
    X = pd.DataFrame({"a": a, "b": b, "kelompok_posisi=Kiper": np.where(pos == "Kiper", 1.0, -1.0)})
    for p in ["Kiper", "Bek Kanan", "Bek Kiri", "Penyerang Tengah"]:
        X[f"posisi_utama={p}"] = np.where(pos == p, 1.0, -1.0)
    m = SegmentedLinearRegression(min_rows=50, temperature=0).fit(X, y)
    assert set(m.groups_) == {"Kiper", "Bek Kanan", "Penyerang Tengah"}
    assert np.abs(m.predict(X) - y).max() < 1e-6
    # baris tanpa posisi -> max model non-kiper (+ bias 0 karena nggak ada di train)
    Xn = X.head(5).copy()
    Xn[[c for c in X if c.startswith("posisi_utama=")]] = -1.0
    Xn["kelompok_posisi=Kiper"] = -1.0
    exp = np.maximum(Xn.a + 2 * Xn.b, 4 * Xn.b) + 60
    assert np.allclose(m.predict(Xn), exp)
    p = m.save(tmp_path / "seg.pkl")
    assert np.array_equal(SegmentedLinearRegression.load(p).predict(X), m.predict(X))


def test_segmented_nan_pakai_model_tanpa_kolom():
    rng = np.random.default_rng(1)
    n = 800
    pos = rng.choice(["Kiper", "Bek Kanan"], n)
    a, b = rng.normal(size=n), rng.normal(size=n)
    y = np.where(pos == "Kiper", 3 * a + b, a + 2 * b) + 60
    X = pd.DataFrame({"a": a, "b": b, "kelompok_posisi=Kiper": np.where(pos == "Kiper", 1.0, -1.0),
                      "posisi_utama=Kiper": np.where(pos == "Kiper", 1.0, -1.0),
                      "posisi_utama=Bek Kanan": np.where(pos == "Bek Kanan", 1.0, -1.0)})
    X.loc[:99, "b"] = np.nan
    m = SegmentedLinearRegression(min_rows=50).fit(X, y)
    assert m.nan_cols_ == ["b"] and ("Kiper", ("b",)) in m.models_
    full = X.index >= 100
    assert np.abs(m.predict(X[full]) - y[full]).max() < 1e-6
    # semua baris uji kosong di b (pola sama) tetap jalan
    assert np.isfinite(m.predict(X.head(50))).all()
