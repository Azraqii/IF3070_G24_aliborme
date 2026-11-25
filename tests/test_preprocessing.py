"""Test preprocessing (D-02 s.d. D-06) dengan data sintetis kecil.

Tidak bergantung pada data/ (di-ignore Git), jadi bisa jalan di mesin siapa pun.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from src import config
from src.evaluation import (
    CLASSIFICATION_METRICS,
    REGRESSION_METRICS,
    KFold,
    StratifiedKFold,
    cross_validate,
)
from src.preprocessing import (
    build_classification_pipeline,
    build_regression_pipeline,
    load_classification,
    load_regression,
)
from src.preprocessing.classification import FixInvalidValues, SentinelToNaN
from src.preprocessing.common import FeatureSelector, PCADF, StandardScalerDF
from src.preprocessing.regression import (
    CategoryProcessor,
    FixLevelLiga,
    GroupMedianImputer,
    OneHotDF,
)


# ---------------------------------------------------------------------- #
# Data sintetis
# ---------------------------------------------------------------------- #
def make_clf(n=300, seed=0, with_nan=True):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = pd.DataFrame({
        "panjang_url": rng.gamma(2.0, 20.0, n) + 10 * y,
        "jumlah_titik": rng.poisson(3 + y, n).astype(float),
        "jumlah_dolar": (rng.random(n) < 0.02).astype(float) * rng.integers(1, 5, n),
        "formulir_login": rng.integers(0, 2, n).astype(float),
        "usia_domain": rng.integers(0, 5000, n).astype(float),
        "durasi_registrasi_domain": rng.integers(0, 3000, n).astype(float),
        "rasio_redirect_eksternal": rng.random(n),
        "laporan_statistik": rng.integers(0, 4, n).astype(float),
        "konstan": np.ones(n),
    })
    X["duplikat"] = X["panjang_url"] * 2.0 + rng.normal(0, 0.01, n)  # |r| ~ 1
    X.loc[rng.random(n) < 0.05, "usia_domain"] = -1
    X.loc[::17, "rasio_redirect_eksternal"] = 2.0
    if with_nan:
        for c in ("panjang_url", "jumlah_titik", "formulir_login"):
            X.loc[rng.random(n) < 0.1, c] = np.nan
    return X, pd.Series(y, name="target")


POSITIONS = ["Bek Tengah", "Gelandang Tengah", "Penyerang Tengah", "Kiper"]
BODY = ["Normal (170-185)", "Kurus (185+)", "Kekar (170-)", "Unik"]


def make_reg(n=300, seed=0):
    rng = np.random.default_rng(seed)
    pos = rng.choice(POSITIONS, n)
    kiper = pos == "Kiper"
    X = pd.DataFrame({
        "potensi": rng.integers(55, 90, n).astype(float),
        "nilai_pasar": rng.lognormal(13, 1.5, n),
        "gaji": rng.lognormal(9, 1.0, n),
        "klausul_pelepasan": rng.lognormal(14, 1.5, n),
        "usia": rng.integers(17, 40, n).astype(float),
        "tinggi_cm": rng.normal(180, 7, n),
        "berat_kg": rng.normal(75, 7, n),
        "level_liga": rng.choice([1, 2, 3, 4], n) + rng.normal(0, 0.02, n),
        "reaksi": rng.integers(40, 90, n).astype(float),
        "umpan_pendek": rng.integers(30, 90, n).astype(float),
        "kiper_menyelam": np.where(kiper, rng.integers(50, 90, n), rng.integers(5, 16, n)).astype(float),
        "kiper_posisi": np.where(kiper, rng.integers(50, 90, n), rng.integers(5, 16, n)).astype(float),
        "kiper_menangkap": np.where(kiper, rng.integers(50, 90, n), rng.integers(5, 16, n)).astype(float),
        "kiper_menendang": np.where(kiper, rng.integers(50, 90, n), rng.integers(5, 16, n)).astype(float),
        "kiper_refleks": np.where(kiper, rng.integers(50, 90, n), rng.integers(5, 16, n)).astype(float),
        "posisi_utama": pos,
        "kaki_dominan": rng.choice(["Kanan", "Kiri"], n),
        "tipe_badan": rng.choice(BODY, n),
    })
    y = 0.5 * X["reaksi"] + 0.2 * X["potensi"] + rng.normal(0, 1, n)
    for c in ("nilai_pasar", "tinggi_cm", "kiper_posisi", "berat_kg"):
        X.loc[rng.random(n) < 0.1, c] = np.nan
    X.loc[rng.random(n) < 0.1, "posisi_utama"] = np.nan
    X.loc[rng.random(n) < 0.1, "tipe_badan"] = np.nan
    return X, y.rename("target")


def _fitted_state(pipe):
    """Salinan semua atribut hasil fit (berakhiran underscore) tiap langkah."""
    out = {}
    for name, step in pipe.steps:
        out[name] = {k: copy.deepcopy(v) for k, v in vars(step).items() if k.endswith("_")}
    return out


def _assert_state_equal(a, b):
    assert a.keys() == b.keys()
    for step in a:
        assert a[step].keys() == b[step].keys()
        for k in a[step]:
            va, vb = a[step][k], b[step][k]
            if isinstance(va, (pd.Series, pd.DataFrame)):
                pd.testing.assert_frame_equal(pd.DataFrame(va), pd.DataFrame(vb))
            elif isinstance(va, np.ndarray):
                np.testing.assert_array_equal(va, vb)
            elif hasattr(va, "components_"):  # objek PCA sklearn
                np.testing.assert_array_equal(va.components_, vb.components_)
            else:
                assert va == vb, f"{step}.{k} berubah"


CLF_VARIANTS = [
    dict(),
    dict(scale=False),
    dict(select=False),
    dict(pca_components=0.9),
    dict(sentinel_flag=True, missing_flags=True),
]
REG_VARIANTS = [
    dict(),
    dict(select=False),
    dict(pca_components=0.9),
    dict(split_categories=False),
    dict(kiper_mean=True, bmi=True),
]


# ---------------------------------------------------------------------- #
# Tidak ada NaN, kolom train == test
# ---------------------------------------------------------------------- #
@pytest.mark.parametrize("kw", CLF_VARIANTS)
def test_clf_no_nan_and_same_columns(kw):
    Xtr, ytr = make_clf(seed=1)
    Xte, _ = make_clf(n=120, seed=2)
    pipe = build_classification_pipeline(**kw)
    A = pipe.fit_transform(Xtr, ytr)
    B = pipe.transform(Xte)
    assert not A.isna().any().any() and not B.isna().any().any()
    assert list(A.columns) == list(B.columns)
    assert isinstance(A, pd.DataFrame) and A.index.equals(Xtr.index)


@pytest.mark.parametrize("kw", REG_VARIANTS)
def test_reg_no_nan_and_same_columns(kw):
    Xtr, ytr = make_reg(seed=1)
    Xte, _ = make_reg(n=120, seed=2)
    pipe = build_regression_pipeline(**kw)
    A = pipe.fit_transform(Xtr, ytr)
    B = pipe.transform(Xte)
    assert not A.isna().any().any() and not B.isna().any().any()
    assert list(A.columns) == list(B.columns)
    assert all(pd.api.types.is_numeric_dtype(A[c]) for c in A.columns)


def test_clf_impute_false_keeps_nan():
    Xtr, ytr = make_clf(seed=1)
    pipe = build_classification_pipeline(impute=False, scale=False, select=False)
    A = pipe.fit_transform(Xtr, ytr)
    assert A["panjang_url"].isna().sum() == Xtr["panjang_url"].isna().sum()
    assert A["usia_domain"].isna().sum() >= (Xtr["usia_domain"] == -1).sum()  # sentinel -> NaN
    with pytest.raises(ValueError):
        build_classification_pipeline(impute=False, pca_components=3)


# ---------------------------------------------------------------------- #
# Anti-leakage: statistik hanya dari train
# ---------------------------------------------------------------------- #
@pytest.mark.parametrize("kw", CLF_VARIANTS)
def test_clf_fit_state_ignores_test(kw):
    Xtr, ytr = make_clf(seed=1)
    pipe = build_classification_pipeline(**kw)
    pipe.fit(Xtr, ytr)
    before = _fitted_state(pipe)
    Xte, _ = make_clf(n=100, seed=2)
    Xte["panjang_url"] = Xte["panjang_url"] * 1000 + 5e6  # test ekstrem
    Xte["jumlah_titik"] = np.nan
    pipe.transform(Xte)
    _assert_state_equal(before, _fitted_state(pipe))


@pytest.mark.parametrize("kw", REG_VARIANTS)
def test_reg_fit_state_ignores_test(kw):
    Xtr, ytr = make_reg(seed=1)
    pipe = build_regression_pipeline(**kw)
    pipe.fit(Xtr, ytr)
    before = _fitted_state(pipe)
    Xte, _ = make_reg(n=100, seed=2)
    Xte["nilai_pasar"] = Xte["nilai_pasar"] * 1e4
    Xte["reaksi"] = 999.0
    pipe.transform(Xte)
    _assert_state_equal(before, _fitted_state(pipe))


def test_statistics_equal_train_only():
    Xtr, ytr = make_clf(seed=1)
    Xte, _ = make_clf(n=100, seed=2)
    Xte["panjang_url"] += 1e6
    pipe = build_classification_pipeline(log1p=False, winsorize=False, select=False)
    pipe.fit(Xtr, ytr)
    imp, sc = pipe.named_steps["impute"], pipe.named_steps["scale"]
    prepared = pipe[:2].transform(Xtr)  # setelah sentinel + fix_values
    assert imp.fill_["panjang_url"] == pytest.approx(prepared["panjang_url"].median())
    assert sc.mean_["jumlah_dolar"] == pytest.approx(pipe[:2].transform(Xtr)["jumlah_dolar"].mean())
    # transform data train sendiri menghasilkan mean ~ 0, test tidak (tidak di-refit)
    assert pipe.transform(Xtr)["panjang_url"].mean() == pytest.approx(0, abs=1e-9)
    assert abs(pipe.transform(Xte)["panjang_url"].mean()) > 1


def test_group_median_uses_train_groups_only():
    tr = pd.DataFrame({"kelompok_posisi": ["A", "A", "B", "B"],
                       "reaksi": [10.0, 20.0, 100.0, 120.0], "usia": [20.0, 22.0, 30.0, 32.0]})
    te = pd.DataFrame({"kelompok_posisi": ["A", "B", "C"],
                       "reaksi": [np.nan, np.nan, np.nan], "usia": [np.nan, np.nan, 99.0]})
    imp = GroupMedianImputer().fit(tr)
    out = imp.transform(te)
    assert out["reaksi"].tolist() == [15.0, 110.0, 60.0]  # C -> median global train (60)
    assert out["usia"].iloc[0] == pytest.approx(26.0)  # profil: median global train
    assert not hasattr(te, "fitted")


def test_pca_and_scaler_fit_on_train_only():
    rng = np.random.default_rng(0)
    tr = pd.DataFrame(rng.normal(size=(50, 4)), columns=list("abcd"))
    te = pd.DataFrame(rng.normal(10, 5, size=(20, 4)), columns=list("abcd"))
    p = PCADF(2).fit(tr)
    comp = p.pca_.components_.copy()
    p.transform(te)
    np.testing.assert_array_equal(comp, p.pca_.components_)
    s = StandardScalerDF().fit(tr)
    np.testing.assert_allclose(s.mean_.to_numpy(), tr.mean().to_numpy())


# ---------------------------------------------------------------------- #
# Transformer individual
# ---------------------------------------------------------------------- #
def test_sentinel_and_fix_values():
    X = pd.DataFrame({"usia_domain": [-1.0, 5.0], "durasi_registrasi_domain": [3.0, -1.0],
                      "rasio_redirect_eksternal": [2.0, 0.4], "laporan_statistik": [0.0, 3.0]})
    out = SentinelToNaN(add_flag=True).fit_transform(X)
    assert out["usia_domain"].isna().tolist() == [True, False]
    assert out["usia_domain_tidak_tersedia"].tolist() == [1.0, 0.0]
    fx = FixInvalidValues().fit_transform(X)
    assert fx["rasio_redirect_eksternal"].tolist() == [1.0, 0.4]
    assert fx["laporan_statistik"].tolist() == [0.0, 1.0]


def test_media_ratio_not_clipped():
    # rasio_media_* berskala 0-100 (valid), tidak boleh di-clip ke [0,1]
    X = pd.DataFrame({"rasio_media_internal": [0.0, 55.0, 100.0]})
    out = FixInvalidValues().fit_transform(X)
    assert out["rasio_media_internal"].tolist() == [0.0, 55.0, 100.0]


def test_fix_level_liga():
    X = pd.DataFrame({"level_liga": [1.0145, 3.0096, 3.6, 4.4, np.nan]})
    out = FixLevelLiga().fit_transform(X)["level_liga"]
    assert out.dropna().tolist() == [1.0, 3.0, 4.0, 4.0] and out.isna().iloc[-1]


def test_category_processor():
    X = pd.DataFrame({"posisi_utama": ["Bek Kiri", np.nan, np.nan, "Penyerang Tengah"],
                      "tipe_badan": ["Kekar (185+)", np.nan, "Unik", "Normal (170-)"],
                      "kaki_dominan": ["Kiri", "Kanan", np.nan, "Kanan"],
                      "kiper_menyelam": [10.0, 80.0, 10.0, 10.0]})
    out = CategoryProcessor().fit_transform(X)
    assert out["kelompok_posisi"].tolist() == ["Bek", "Kiper", "Tidak Diketahui", "Penyerang"]
    assert out["tipe_badan_dasar"].tolist() == ["Kekar", "Tidak Diketahui", "Unik", "Normal"]
    assert out["posisi_utama"].iloc[1] == "Tidak Diketahui"
    assert out["kaki_dominan"].iloc[2] == "Tidak Diketahui"


def test_unseen_category_in_test_no_error():
    Xtr, ytr = make_reg(seed=1)
    Xte, _ = make_reg(n=60, seed=2)
    Xte["posisi_utama"] = "Pemain Baru"
    Xte["tipe_badan"] = "Raksasa (999+)"
    Xte["kaki_dominan"] = "Dua Kaki"
    pipe = build_regression_pipeline()
    pipe.fit(Xtr, ytr)
    B = pipe.transform(Xte)
    assert not B.isna().any().any()
    dummies = [c for c in B.columns if c.startswith(("posisi_utama=", "kaki_dominan=", "tipe_badan_dasar="))]
    assert dummies and (B[dummies].abs().sum().sum() >= 0)

    ohe = OneHotDF(cols=("kaki_dominan",), drop_reference=False).fit(
        pd.DataFrame({"kaki_dominan": ["Kanan", "Kiri", "Kanan"]}))
    out = ohe.transform(pd.DataFrame({"kaki_dominan": ["Kiri", "Baru", None]}))
    assert out.columns.tolist() == ["kaki_dominan=Kanan", "kaki_dominan=Kiri"]
    assert out.to_numpy().tolist() == [[0.0, 1.0], [0.0, 0.0], [0.0, 0.0]]


def test_feature_selector_drops_lower_target_corr_of_pair():
    rng = np.random.default_rng(0)
    y = rng.normal(size=200)
    a = y + rng.normal(0, 0.1, 200)            # korelasi tinggi ke y
    b = a + rng.normal(0, 0.01, 200)           # hampir kembar a, korelasi y sedikit beda
    X = pd.DataFrame({"a": a, "b": b, "c": rng.normal(size=200), "k": np.ones(200)})
    sel = FeatureSelector(corr_threshold=0.95).fit(X, y)
    assert "k" in sel.dropped_ and sel.dropped_["k"] == "variance~0"
    assert len({"a", "b"} & set(sel.selected_)) == 1 and "c" in sel.selected_
    kept = ({"a", "b"} & set(sel.selected_)).pop()
    ra, rb = abs(np.corrcoef(a, y)[0, 1]), abs(np.corrcoef(b, y)[0, 1])
    assert kept == ("a" if ra >= rb else "b")
    assert list(sel.transform(X).columns) == sel.selected_


def test_winsorizer_skips_sparse_columns():
    # kolom hampir semua 0: kuantil 1% dan 99% sama -> tidak boleh jadi konstan
    from src.preprocessing.classification import Winsorizer
    x = np.zeros(500)
    x[:3] = [1, 5, 9]
    X = pd.DataFrame({"jarang": x, "normal": np.arange(500, dtype=float)})
    w = Winsorizer().fit(X)
    out = w.transform(X)
    assert "jarang" not in w.bounds_ and out["jarang"].max() == 9
    assert out["normal"].max() < 499 and out["normal"].min() > 0


# ---------------------------------------------------------------------- #
# Deterministik dan integrasi dengan harness evaluasi
# ---------------------------------------------------------------------- #
def test_deterministic_two_runs_identical():
    for builder, maker, kw in [
        (build_classification_pipeline, make_clf, dict(pca_components=0.9)),
        (build_regression_pipeline, make_reg, dict(pca_components=0.9)),
    ]:
        Xtr, ytr = maker(seed=1)
        Xte, _ = maker(n=80, seed=2)
        runs = []
        for _ in range(2):
            p = builder(**kw)
            runs.append((p.fit_transform(Xtr, ytr), p.transform(Xte)))
        pd.testing.assert_frame_equal(runs[0][0], runs[1][0])
        pd.testing.assert_frame_equal(runs[0][1], runs[1][1])


def test_pipeline_exposes_fitted_steps_and_input_not_mutated():
    Xtr, ytr = make_clf(seed=1)
    snapshot = Xtr.copy()
    pipe = build_classification_pipeline().fit(Xtr, ytr)
    assert [n for n, _ in pipe.steps][:2] == ["sentinel", "fix_values"]
    assert hasattr(pipe.named_steps["impute"], "fill_")
    pd.testing.assert_frame_equal(Xtr, snapshot)


def test_works_inside_cross_validate():
    from sklearn.linear_model import LinearRegression, LogisticRegression

    X, y = make_clf(seed=3)
    r = cross_validate(LogisticRegression(max_iter=1000), X, y,
                       cv=StratifiedKFold(3, random_state=config.SEED),
                       metrics=CLASSIFICATION_METRICS,
                       preprocessor=build_classification_pipeline())
    assert 0.5 < r.mean("roc_auc") <= 1.0
    Xr, yr = make_reg(seed=3)
    r = cross_validate(LinearRegression(), Xr, yr, cv=KFold(3, random_state=config.SEED),
                       metrics=REGRESSION_METRICS, preprocessor=build_regression_pipeline())
    assert r.mean("rmse") < yr.std()


# ---------------------------------------------------------------------- #
# Loader
# ---------------------------------------------------------------------- #
def test_loaders_read_id_as_string(tmp_path, monkeypatch):
    for kind, attr in (("clf", "CLF"), ("reg", "REG")):
        tr, te = tmp_path / f"{kind}_train.csv", tmp_path / f"{kind}_test.csv"
        tr.write_text("id,f1,target\n00123,1.0,0\n0045e1,2.0,1\n")
        te.write_text("id,f1\n00999,3.0\n")
        monkeypatch.setattr(config, f"{attr}_TRAIN", tr)
        monkeypatch.setattr(config, f"{attr}_TEST", te)
    for load in (load_classification, load_regression):
        X, y, Xt, ids = load()
        assert list(X.columns) == ["f1"] == list(Xt.columns)
        assert y.tolist() == [0, 1] and ids.tolist() == ["00999"]
