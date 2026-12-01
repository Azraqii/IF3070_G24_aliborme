
"""Eksperimen Logistic Regression pada training split dengan CV fold-local."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from threadpoolctl import threadpool_limits

from src.config import SEED
from src.evaluation import CLASSIFICATION_METRICS, StratifiedKFold, cross_validate
from src.models.logistic_regression import LogisticRegressionScratch
from src.preprocessing import build_classification_pipeline


@dataclass(frozen=True)
class LogRegConfig:
    penalty: str | None = None
    C: float = 1.0
    learning_rate: float = 0.3
    l1_ratio: float = 0.5
    max_iter: int = 4000

    def make_model(self, seed=SEED):
        return LogisticRegressionScratch(**vars(self), tol=1e-5, random_state=seed)


def checked_features(prep, X, columns=None):
    features = prep.transform(X)
    if columns is not None and not features.columns.equals(columns):
        raise ValueError("Urutan kolom hasil preprocessing berubah.")
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("Hasil preprocessing harus numerik dan finite.")
    return features


def run_logreg_search(X, y, seed=SEED, min_gain=0.0001, budget=20):
    """Kembalikan baseline, hasil terpilih, tabel CV, log pencarian, dan loss fold."""
    from dataclasses import replace

    if not 2 <= budget <= 20 or not np.isfinite(min_gain) or min_gain < 0:
        raise ValueError("budget harus di [2, 20] dan min_gain harus finite dan >= 0.")
    cv = StratifiedKFold(5, random_state=seed)
    folds = list(cv.split(X, y))
    prep = build_classification_pipeline()
    cache, histories, log = {}, {}, []

    def evaluate(config, parent, changed, phase):
        if config not in cache:
            result = cross_validate(
                config.make_model(seed), X, y, cv=cv, metrics=CLASSIFICATION_METRICS,
                preprocessor=prep, return_models=True,
            )
            row = {
                f"{metric}_{stat}": float(value)
                for metric, stats in result.summary().iterrows()
                for stat, value in stats.items()
            }
            train_auc, models = [], []
            for (idx, val_idx), (model, fold_prep) in zip(folds, result.models):
                train = checked_features(fold_prep, X.iloc[idx])
                checked_features(fold_prep, X.iloc[val_idx], train.columns)
                train_auc.append(CLASSIFICATION_METRICS["roc_auc"](
                    np.asarray(y)[idx], model.predict_proba(train)[:, 1]
                ))
                models.append(model)
            name = f"LogReg {len(cache) + 1:02d}"
            converged = sum(model.converged_ for model in models)
            row.update(
                name=name, **vars(config), train_roc_auc_mean=np.mean(train_auc),
                converged_folds=converged, iterations_max=max(m.n_iter_ for m in models),
                effective_lr_min=min(m.effective_learning_rate_ for m in models),
                loss_increase_folds=sum(bool(np.any(np.diff(m.history_["loss"]) > 1e-10))
                                        for m in models),
                zero_coef_mean=np.mean([np.count_nonzero(m.coef_ == 0) for m in models]),
            )
            cache[config] = row
            histories[name] = [m.history_["loss"] for m in models]
        row = cache[config]
        event = dict(row, parent=cache[parent]["name"] if parent else None,
                     changed=changed, phase=phase, accepted=False, reason="")
        log.append(event)
        return event

    def with_retry(config, parent, changed, phase, limit):
        event = evaluate(config, parent, changed, phase)
        if event["converged_folds"] < 5:
            event["reason"] = "Belum konvergen di semua fold"
            if config.max_iter == 4000:
                retry = replace(config, max_iter=16000)
                if retry in cache or len(cache) < limit:
                    event = evaluate(retry, config, "max_iter", phase)
                    config = retry
                    if event["converged_folds"] < 5:
                        event["reason"] = "Batas iterasi lanjutan tercapai"
        return config, event

    def rank(event):
        return (-event["roc_auc_mean"], event["roc_auc_std"], event["fit_time_mean"])

    def select(options):
        eligible = [(c, e) for c, e in options if e["converged_folds"] == 5]
        return min(eligible, key=lambda pair: rank(pair[1])) if eligible else None

    def neighbors(config):
        axes = {"learning_rate": [0.01, 0.03, 0.1, 0.3]}
        if config.penalty:
            axes = {"C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0], **axes}
        if config.penalty == "elasticnet":
            axes["l1_ratio"] = [0.25, 0.5, 0.75]
        for key, values in axes.items():
            index = values.index(getattr(config, key))
            for adjacent in (index - 1, index + 1):
                if 0 <= adjacent < len(values):
                    yield replace(config, **{key: values[adjacent]}), key

    def stop(config, phase, reason):
        log.append({"name": cache[config]["name"], "phase": phase, "accepted": False,
                    "reason": reason})

    def climb(config, event, phase, limit):
        while True:
            options = []
            budget_limited = False
            for candidate, changed in neighbors(config):
                if candidate not in cache and len(cache) >= limit:
                    budget_limited = True
                    continue
                options.append(with_retry(candidate, config, changed, phase, limit))
            best = select(options)
            gain = best[1]["roc_auc_mean"] - event["roc_auc_mean"] if best else -np.inf
            for _, alternative in options:
                if not alternative["reason"]:
                    alternative["reason"] = "Tetangga tidak dipilih"
            if best is None or gain <= min_gain:
                reason = ("Anggaran tahap tercapai" if budget_limited else
                          "Tidak ada tetangga konvergen dengan kenaikan di atas ambang")
                stop(config, phase, reason)
                return config, event
            config, event = best
            event.update(accepted=True, reason=f"ROC-AUC naik {gain:.6f}")

    with threadpool_limits(limits=1, user_api="blas"):
        defaults = [LogRegConfig(), LogRegConfig(penalty="l2")]
        for config in defaults:
            evaluate(config, None, None, "Baseline")
        baseline_options = [
            with_retry(config, None, None, "Baseline", budget)
            if cache[config]["converged_folds"] < 5 else
            (config, next(event for event in log if event["name"] == cache[config]["name"]))
            for config in defaults
        ]
        baseline = select(baseline_options)
        if baseline is None:
            stop(defaults[0], "Baseline", "Kedua baseline belum konvergen")
            winner = None
        else:
            baseline[1].update(accepted=True, reason="Baseline konvergen terbaik")
            finalists = [climb(*baseline, "Dari baseline", max(len(cache), budget - 10))]
            penalties = [p for p in ("l1", "l2", "elasticnet") if p != baseline[0].penalty]
            for index, penalty in enumerate(penalties):
                if len(cache) >= budget:
                    break
                remaining = len(penalties) - index - 1
                limit = budget - remaining * 3
                start = LogRegConfig(penalty=penalty, C=0.1)
                config, event = with_retry(start, None, None, f"Mulai {penalty}", limit)
                if event["converged_folds"] == 5:
                    event.update(accepted=True, reason="Titik awal konvergen")
                    finalists.append(climb(config, event, f"Mulai {penalty}", limit))
                else:
                    stop(config, f"Mulai {penalty}", event["reason"])
            best = select(finalists)
            winner = (best if best[1]["roc_auc_mean"] - baseline[1]["roc_auc_mean"] > min_gain
                      else baseline)
            stop(winner[0], "Seleksi akhir",
                 "Anggaran total tercapai" if len(cache) >= budget else "Pencarian selesai")

    table = pd.DataFrame(cache.values()).set_index("name")
    return baseline, winner, table, pd.DataFrame(log), histories


class LogRegInteractions(BaseEstimator, TransformerMixin):
    """Produk fitur standar, dengan skala produk dipelajari dari training fold."""

    def __init__(self, mode):
        self.mode = mode

    def _products(self, X):
        from itertools import combinations

        columns = ("indeks_google", "peringkat_halaman", "usia_domain",
                   "jumlah_hyperlink", "rasio_digit_url", "domain_di_judul")
        pairs = list(combinations(columns, 2))
        if self.mode == "google":
            pairs = [pair for pair in pairs if pair[0] == columns[0]]
        return pd.DataFrame({f"{a} * {b}": X[a] * X[b]
                             for a, b in pairs if a in X and b in X}, index=X.index)

    def fit(self, X, y=None):
        products = self._products(X)
        self.mean_ = products.mean()
        self.std_ = products.std(ddof=0).replace(0, 1)
        return self

    def transform(self, X):
        products = (self._products(X) - self.mean_) / self.std_
        return pd.concat([X, products], axis=1)


def build_logreg_fine_tuning_pipeline(winsorize=True, interactions="none"):
    prep = build_classification_pipeline(winsorize=winsorize)
    if interactions != "none":
        prep.steps.append(("interactions", LogRegInteractions(interactions)))
    return prep


def run_logreg_fine_tuning(X, y, cache_path, baseline_roc_auc, seed=SEED):
    """Bandingkan tetangga baseline Kaggle. Cache menyimpan skor tiap fold."""
    from hashlib import sha256
    from pathlib import Path

    from src.models import logistic_regression
    from src.preprocessing import classification, common

    cv = StratifiedKFold(5, random_state=seed)
    cache_path = Path(cache_path)
    digest = sha256(str(seed).encode())
    for frame in (X, y):
        digest.update(pd.util.hash_pandas_object(frame).to_numpy().tobytes())
    digest.update(repr(list(X.columns)).encode())
    for module in (logistic_regression, classification, common):
        digest.update(Path(module.__file__).read_bytes())
    fingerprint = digest.hexdigest()

    def evaluate(penalty, C, l1_ratio=0.5, winsorize=True, interactions="none"):
        config = LogRegConfig(penalty=penalty, C=C, l1_ratio=l1_ratio, max_iter=16000)
        key = f"{penalty}/{C}/{l1_ratio}/{winsorize}"
        if interactions != "none":
            interaction_code = Path(__file__).read_text(encoding="utf8").split(
                "class LogRegInteractions(", 1
            )[1].split("def run_logreg_fine_tuning", 1)[0]
            key += f"/{interactions}/{sha256(interaction_code.encode()).hexdigest()[:12]}"
        if key not in cache:
            result = cross_validate(
                config.make_model(seed), X, y, cv=cv,
                metrics={"roc_auc": CLASSIFICATION_METRICS["roc_auc"]},
                preprocessor=build_logreg_fine_tuning_pipeline(winsorize, interactions),
                return_models=True,
            )
            scores = result.scores["roc_auc"]
            cache[key] = dict(
                key=key, fingerprint=fingerprint, **vars(config), winsorize=winsorize,
                interactions=interactions,
                roc_auc_mean=scores.mean(), roc_auc_std=scores.std(),
                fit_time_mean=result.scores["fit_time"].mean(),
                converged_folds=sum(m.converged_ for m, _ in result.models),
                iterations_max=max(m.n_iter_ for m, _ in result.models),
                **{f"auc_fold_{i}": auc for i, auc in enumerate(scores, 1)},
            )
            temp = cache_path.with_suffix(".tmp")
            pd.DataFrame(cache.values()).to_csv(temp, index=False)
            temp.replace(cache_path)
        row = cache[key]
        print(f"{key}: AUC={row['roc_auc_mean']:.7f}, "
              f"konvergen={row['converged_folds']}/5", flush=True)
        return row

    cache = {}
    if cache_path.is_file():
        previous = pd.read_csv(cache_path)
        cache = {row["key"]: row for row in previous.to_dict("records")
                 if row["fingerprint"] == fingerprint}
    rows = []
    with threadpool_limits(limits=1, user_api="blas"):
        for args in (("elasticnet", 0.05), ("elasticnet", 0.2),
                     ("elasticnet", 0.1, 0.75), ("l1", 0.15), ("l1", 0.25),
                     ("l2", 0.2), ("elasticnet", 0.1, 0.5, False)):
            rows.append(evaluate(*args))
        for mode in ("google", "pairwise"):
            rows.append(evaluate("elasticnet", 0.1, 0.5, True, mode))
        for mode, penalty, C in (("google", "elasticnet", 0.2),
                                 ("pairwise", "elasticnet", 0.2),
                                 ("pairwise", "l1", 0.15)):
            rows.append(evaluate(penalty, C, 0.5, True, mode))
    table = pd.DataFrame(rows).set_index("key")
    table["interactions"] = table["interactions"].fillna("none")
    return table.drop(columns="fingerprint").sort_values("roc_auc_mean", ascending=False)
