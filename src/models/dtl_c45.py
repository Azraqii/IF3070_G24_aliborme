"""Decision Tree Learning C4.5 from scratch.

PIC: Orang 2 (T-01 core, T-02 null handling, T-03 pruning, T-04 save/load
+ banding sklearn, bonus gambar tree top_n).

Referensi:
- J. R. Quinlan, C4.5: Programs for Machine Learning, Morgan Kaufmann, 1993
  (gain ratio, syarat gain >= rata-rata, fractional instances untuk missing value).
- I. H. Witten, E. Frank, M. A. Hall, Data Mining, 3rd ed., 2011, Sec. 6.1
  (estimasi error pesimistik dengan upper confidence bound untuk pruning).
- N. U. Maulidevi, IF3270 DTL-03, Issues in DTL-01/02/03/04 (video kuliah).
"""
from __future__ import annotations

from pathlib import Path
from statistics import NormalDist

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.models.base import BaseClassifier


def entropy(counts):
    total = counts.sum(-1, keepdims=True)
    p = np.divide(counts, total, out=np.zeros_like(counts, dtype=float), where=total > 0)
    return -(p * np.log2(np.where(p > 0, p, 1))).sum(-1)


def information_gain(parent_counts, branch_counts, known_frac):
    # Gain(S, A) = F x (H(S) - sum |Si|/|S| * H(Si)), F = fraksi bobot data yang nilai A-nya tidak null
    branch_weights = branch_counts.sum(-1)
    child_entropy = (branch_weights * entropy(branch_counts)).sum(-1) / parent_counts.sum()
    return known_frac * (entropy(parent_counts) - child_entropy)


def split_info(branch_weights, missing_weight):
    # SplitInfo(S, A) = -sum |Si|/|S| log2(|Si|/|S|), data null dihitung sebagai cabang tersendiri
    missing = np.full(branch_weights.shape[:-1] + (1,), missing_weight)
    return entropy(np.concatenate([branch_weights, missing], -1))


def gain_ratio(gain, split_info_value):
    # GainRatio = Gain / SplitInfo; split tanpa gain atau split_info = 0 ditandai -1 (tidak dipakai)
    valid = (gain > 0) & (split_info_value > 0)
    return np.where(valid, gain / np.where(split_info_value > 0, split_info_value, 1), -1.0)


def pessimistic_error(errors, n, z):
    # estimasi jumlah error = n x batas atas error rate (aproksimasi normal) pada confidence cf
    if n <= 0:
        return 0.0
    f = errors / n
    upper = (f + z * z / (2 * n) + z * np.sqrt(f * (1 - f) / n + z * z / (4 * n * n))) / (1 + z * z / n)
    return n * upper


class Node:
    def __init__(self, dist, depth):
        self.dist, self.depth = dist, depth  # dist = jumlah bobot per kelas
        self.feature = self.threshold = self.values = self.fracs = None
        self.children, self.gain_ratio = [], 0.0

    @property
    def is_leaf(self):
        return not self.children


class C45DecisionTree(BaseClassifier):
    def __init__(self, max_depth: int | None = None, min_samples_split: int = 2, min_gain_ratio: float = 0.0,
                 pruning: str | None = "pessimistic", cf: float = 0.25, laplace: float = 1.0,
                 categorical_cols: list[str] | None = None, random_state: int | None = 42):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_gain_ratio = min_gain_ratio
        self.pruning = pruning
        self.cf = cf
        self.laplace = laplace
        self.categorical_cols = categorical_cols
        self.random_state = random_state

    def fit(self, X, y, sample_weights=None) -> "C45DecisionTree":
        if self.pruning not in (None, "pessimistic"):
            raise ValueError("pruning harus None atau 'pessimistic'")
        X = pd.DataFrame(X)
        self.feature_names_ = list(X.columns)
        if self.categorical_cols is not None:
            self.cat_cols_ = list(self.categorical_cols)
        else:
            self.cat_cols_ = []
            for c in X.columns:
                is_binary = X[c].nunique(dropna=True) <= 2
                is_text = not pd.api.types.is_numeric_dtype(X[c])
                if is_binary or is_text:
                    self.cat_cols_.append(c)
        self.codes_ = {}
        for c in self.cat_cols_:
            if not pd.api.types.is_numeric_dtype(X[c]):
                self.codes_[c] = {v: i for i, v in enumerate(X[c].dropna().unique())}
        self.is_cat_ = np.array([c in self.cat_cols_ for c in self.feature_names_])
        self.classes_, y_idx = np.unique(np.asarray(y), return_inverse=True)
        self._Y = np.eye(len(self.classes_))[y_idx]
        w = np.ones(len(y_idx)) if sample_weights is None else np.asarray(sample_weights, float)
        self.tree_ = self._grow(self._matrix(X), np.arange(len(y_idx)), w, 0)
        if self.pruning == "pessimistic":
            self._prune(self.tree_, NormalDist().inv_cdf(1 - self.cf))
        del self._Y
        return self

    def _matrix(self, X):
        X = pd.DataFrame(X)[self.feature_names_].copy()
        for c, m in self.codes_.items():
            X[c] = X[c].map(lambda v: m.get(v, -1) if pd.notna(v) else np.nan)
        return X.to_numpy(dtype=float)

    def _grow(self, X, idx, w, depth):
        Yw = self._Y[idx] * w[:, None]
        node = Node(Yw.sum(0), depth)
        too_deep = self.max_depth is not None and depth >= self.max_depth
        too_small = node.dist.sum() < self.min_samples_split
        pure = (node.dist > 0).sum() < 2
        if too_deep or too_small or pure:
            return node
        best = self._best_split(X[idx], Yw)
        if best is None or best[0] < self.min_gain_ratio:
            return node
        node.gain_ratio, node.feature, node.threshold, node.values = best
        col = X[idx, node.feature]
        miss = np.isnan(col)
        masks = self._branch_masks(node, col)
        known_w = np.array([w[m].sum() for m in masks])
        node.fracs = known_w / known_w.sum()
        for m, frac in zip(masks, node.fracs):
            sub = m | miss
            node.children.append(self._grow(X, idx[sub], np.where(miss[sub], w[sub] * frac, w[sub]), depth + 1))
        return node

    def _best_split(self, Xn, Yw):
        total_w = Yw.sum()
        candidates = []  # (gain, gain_ratio, fitur, threshold, values)
        for f in range(Xn.shape[1]):
            known = ~np.isnan(Xn[:, f])
            x, Yk = Xn[known, f], Yw[known]
            if len(x) < 2 or Yk.sum() <= 0:
                continue
            known_frac = Yk.sum() / total_w
            missing_w = total_w - Yk.sum()
            if self.is_cat_[f]:
                split = self._categorical_split(x, Yk, known_frac, missing_w)
            else:
                split = self._numeric_split(x, Yk, known_frac, missing_w)
            if split is not None:
                gain, ratio, threshold, values = split
                candidates.append((gain, ratio, f, threshold, values))
        if not candidates:
            return None
        avg_gain = np.mean([c[0] for c in candidates])
        eligible = [c for c in candidates if c[0] >= avg_gain - 1e-12]
        best = max(eligible, key=lambda c: c[1])
        return best[1:]  # (gain_ratio, fitur, threshold, values)

    def _categorical_split(self, x, Yk, known_frac, missing_w):
        values = np.unique(x)
        if len(values) < 2:
            return None
        branch_counts = np.array([Yk[x == v].sum(0) for v in values])
        gain = information_gain(Yk.sum(0), branch_counts, known_frac)
        ratio = float(gain_ratio(gain, split_info(branch_counts.sum(1), missing_w)))
        return (gain, ratio, None, values) if ratio >= 0 else None

    def _numeric_split(self, x, Yk, known_frac, missing_w):
        order = np.argsort(x, kind="mergesort")
        x, Yk = x[order], Yk[order]
        cut = np.nonzero(x[1:] != x[:-1])[0]
        if not len(cut):
            return None
        # semua kandidat dihitung sekaligus: baris ke-i = bobot kelas di kiri/kanan threshold ke-i
        left_counts = np.cumsum(Yk, 0)[cut]
        right_counts = Yk.sum(0) - left_counts
        branch_counts = np.stack([left_counts, right_counts], 1)
        gains = information_gain(Yk.sum(0), branch_counts, known_frac)
        ratios = gain_ratio(gains, split_info(branch_counts.sum(2), missing_w))
        i = int(np.argmax(ratios))
        if ratios[i] < 0:
            return None
        threshold = (x[cut[i]] + x[cut[i] + 1]) / 2
        return gains[i], float(ratios[i]), threshold, None

    @staticmethod
    def _branch_masks(node, col):
        if node.threshold is not None:
            return [col <= node.threshold, col > node.threshold]
        return [col == v for v in node.values]

    def _prune(self, node, z):
        n = node.dist.sum()
        leaf_error = pessimistic_error(n - node.dist.max(), n, z)
        if node.is_leaf:
            return leaf_error
        subtree_error = sum(self._prune(child, z) for child in node.children)
        if leaf_error <= subtree_error + 0.1:
            node.children, node.feature = [], None
            return leaf_error
        return subtree_error

    def _leaf_proba(self, node):
        return (node.dist + self.laplace) / (node.dist.sum() + self.laplace * len(node.dist))

    def predict_proba(self, X) -> np.ndarray:
        self._check_is_fitted()
        Xa = self._matrix(X)
        out = np.zeros((len(Xa), len(self.classes_)))
        self._route(self.tree_, Xa, np.arange(len(Xa)), np.ones(len(Xa)), out)
        return out

    def _route(self, node, X, idx, w, out):
        if not len(idx):
            return
        if node.is_leaf:
            out[idx] += w[:, None] * self._leaf_proba(node)
            return
        col = X[idx, node.feature]
        miss = np.isnan(col)
        masks = self._branch_masks(node, col)
        unseen = ~miss & ~np.any(masks, 0)
        out[idx[unseen]] += w[unseen, None] * self._leaf_proba(node)
        for m, child, frac in zip(masks, node.children, node.fracs):
            sub = m | miss
            self._route(child, X, idx[sub], np.where(miss[sub], w[sub] * frac, w[sub]), out)

    def predict(self, X) -> np.ndarray:
        self._check_is_fitted()
        return self.classes_[np.argmax(self.predict_proba(X), 1)]

    def nodes(self, node=None):
        node = node or self.tree_
        yield node
        for c in node.children:
            yield from self.nodes(c)

    def get_n_leaves(self) -> int:
        return sum(n.is_leaf for n in self.nodes())

    def get_depth(self) -> int:
        return max(n.depth for n in self.nodes())

    def _edge_labels(self, node):
        if node.threshold is not None:
            return [f"<= {node.threshold:.4g}", f"> {node.threshold:.4g}"]
        inv = {i: v for v, i in self.codes_.get(self.feature_names_[node.feature], {}).items()}
        return [f"= {inv.get(v, format(v, 'g'))}" for v in node.values]

    def plot_tree(self, output_path, top_n=3, figsize=None) -> Path:
        self._check_is_fitted()
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        boxes, edges, cursor = [], [], [0]

        def layout(node, depth):
            cut = not node.is_leaf and depth >= top_n
            if node.is_leaf or cut:
                x = cursor[0]
                cursor[0] += 1
            else:
                xs = [layout(c, depth + 1) for c in node.children]
                x = float(np.mean(xs))
                edges.extend((x, cx, -depth, lab) for cx, lab in zip(xs, self._edge_labels(node)))
            head = "LEAF" if node.is_leaf else f"{self.feature_names_[node.feature]}\nGR={node.gain_ratio:.3f}"
            text = f"{head}\nn={node.dist.sum():.1f}\nP(1)={self._leaf_proba(node)[-1]:.2f}" + ("\n[subtree]" if cut else "")
            boxes.append((x, -depth, text, node.is_leaf))
            return x

        layout(self.tree_, 0)
        fig, ax = plt.subplots(figsize=figsize or (max(8, 1.6 * cursor[0]), 1.9 * (top_n + 1)))
        for x0, x1, y, lab in edges:
            ax.plot([x0, x1], [y, y - 1], color="gray", lw=1, zorder=1)
            ax.text((x0 + x1) / 2, y - 0.5, lab, fontsize=7, ha="center", va="center", backgroundcolor="white")
        for x, y, text, leaf in boxes:
            ax.text(x, y, text, fontsize=7, ha="center", va="center", zorder=2,
                    bbox=dict(boxstyle="round", fc="#d9f2d9" if leaf else "#dbe8f7", ec="black", lw=0.6))
        ax.set_xlim(-1, cursor[0])
        ax.set_ylim(-top_n - 0.7, 0.7)
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        return output_path
