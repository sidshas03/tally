"""Calibration maps and reliability measurement.

ECE = sum_b (n_b / N) * |acc_b - conf_b|, with conf_b the mean predicted
confidence and acc_b the empirical accuracy in bin b. We report equal-width
(15 bins, the common convention) and equal-mass bins, because equal-width ECE
hides miscalibration when almost all mass sits in the top bin, which is
exactly the case here.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

EPS = 1e-6


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


class Identity:
    name = "uncalibrated"

    def fit(self, p, y):
        return self

    def transform(self, p):
        return np.asarray(p, float)


class Platt:
    name = "platt"

    def fit(self, p, y):
        self.lr = LogisticRegression(C=1e6).fit(_logit(p).reshape(-1, 1), y)
        return self

    def transform(self, p):
        return self.lr.predict_proba(_logit(p).reshape(-1, 1))[:, 1]


class Isotonic:
    name = "isotonic"

    def fit(self, p, y):
        self.ir = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)
        return self

    def transform(self, p):
        return self.ir.transform(np.asarray(p, float))


@dataclass
class Bin:
    lo: float
    hi: float
    n: int
    conf: float
    acc: float


def bins(p, y, n_bins=15, strategy="uniform") -> list[Bin]:
    p, y = np.asarray(p, float), np.asarray(y, float)
    if strategy == "uniform":
        edges = np.linspace(0, 1, n_bins + 1)
    else:
        edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
        edges[0], edges[-1] = 0.0, 1.0
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    out = []
    for b in range(len(edges) - 1):
        m = idx == b
        if m.any():
            out.append(Bin(float(edges[b]), float(edges[b + 1]), int(m.sum()),
                           float(p[m].mean()), float(y[m].mean())))
    return out


def ece(p, y, n_bins=15, strategy="uniform") -> float:
    bs = bins(p, y, n_bins, strategy)
    n = sum(b.n for b in bs)
    return float(sum(b.n / n * abs(b.acc - b.conf) for b in bs))


def mce(p, y, n_bins=15, strategy="uniform") -> float:
    return float(max(abs(b.acc - b.conf) for b in bins(p, y, n_bins, strategy)))


def brier(p, y) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def log_loss(p, y) -> float:
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def cluster_bootstrap(stat, clusters: np.ndarray, *arrays, B: int = 400, seed: int = 0):
    """Percentile CI that resamples whole clusters. Instalments of one payment
    are not independent, so resampling rows would make the CI too narrow."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(clusters, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    starts = np.searchsorted(inv[order], np.arange(len(uniq)))
    ends = np.append(starts[1:], len(inv))
    vals = []
    for _ in range(B):
        pick = rng.integers(0, len(uniq), len(uniq))
        rows = np.concatenate([order[starts[c]:ends[c]] for c in pick])
        vals.append(stat(*(a[rows] for a in arrays)))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


class PostAssignment:
    """Calibration after the one-to-one slot step.

    Winning or losing a contested slot is information the pre-assignment
    probability never saw: winners are more often right than their p says,
    losers much less often. So we fit one isotonic map per group on the
    calibration split, on top of the pre-assignment calibrated p.
    """
    name = "post_assignment_isotonic"

    def fit(self, p, y, lost):
        p, y, lost = np.asarray(p, float), np.asarray(y), np.asarray(lost, bool)
        self.maps = {g: Isotonic().fit(p[lost == g], y[lost == g]) for g in (False, True)}
        return self

    def transform(self, p, lost):
        p, lost = np.asarray(p, float), np.asarray(lost, bool)
        out = np.empty(len(p))
        for g, m in self.maps.items():
            k = lost == g
            if k.any():
                out[k] = m.transform(p[k])
        return out
