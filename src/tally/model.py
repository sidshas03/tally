"""Two-stage scorer.

Stage 1 (pair model): P(candidate is the true order | pair features). A ranker.
Stage 2 (decision model): P(top-1 candidate is correct | top-1 features, how it
compares with the runners-up). This is the number we calibrate and route on,
because routing decides about the chosen match, not about a pair in isolation.

Stage-2 training rows use out-of-fold stage-1 scores (GroupKFold by payment), so
stage 2 learns how stage 1 behaves on data it has not seen.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from .candidates import PAIR_FEATURES

DECISION_FEATURES = ["s1_top", "s1_second", "s1_gap", "s1_share", "n_cand", "n_close",
                     "abs_log_rho", "lag_days", "inst_match", "city_prefix", "split_order",
                     "has_voucher", "n_cand_city", "amount_rank", "method_credit", "method_boleto",
                     "inst_total", "log_amount"]
# whether the record has a ledger match at all also depends on how much total
# score mass the candidate set has, not only on the top candidate
EXISTS_FEATURES = DECISION_FEATURES + ["s1_sum"]


def _hgb(seed: int = 0) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
                                          min_samples_leaf=40, l2_regularization=1.0,
                                          early_stopping=True, validation_fraction=0.1,
                                          random_state=seed)


def fit_pair_model(pairs: pd.DataFrame, y: np.ndarray) -> HistGradientBoostingClassifier:
    return _hgb().fit(pairs[PAIR_FEATURES].to_numpy(np.float32), y)


def oof_pair_scores(pairs: pd.DataFrame, y: np.ndarray, groups: np.ndarray, k: int = 5) -> np.ndarray:
    out = np.zeros(len(pairs))
    X = pairs[PAIR_FEATURES].to_numpy(np.float32)
    for tr, te in GroupKFold(n_splits=k).split(X, y, groups):
        out[te] = _hgb().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return out


def decision_frame(pairs: pd.DataFrame, s1: np.ndarray, n_records: int) -> pd.DataFrame:
    """One row per record: its top-1 candidate plus competition features.
    Records with no candidates get a row with top led_i = -1."""
    p = pairs.assign(s1=s1).sort_values(["rec_i", "s1"], ascending=[True, False])
    g = p.groupby("rec_i", sort=False)
    top = g.head(1).set_index("rec_i")
    second = g.nth(1).set_index("rec_i").s1.rename("s1_second")
    tot = g.s1.sum().rename("s1_sum")
    d = top.join(second).join(tot)
    d["s1_second"] = d.s1_second.fillna(0.0)
    d["s1_top"] = d.s1
    d["s1_gap"] = d.s1_top - d.s1_second
    d["s1_share"] = d.s1_top / d.s1_sum.clip(lower=1e-9)
    d["n_close"] = p.assign(top=p.rec_i.map(d.s1_top)).query("s1 >= 0.5 * top").groupby("rec_i").size()
    d = d.reindex(range(n_records))
    d["led_i"] = d.led_i.fillna(-1).astype(int)
    d["has_candidate"] = d.led_i >= 0
    d[EXISTS_FEATURES] = d[EXISTS_FEATURES].fillna(0.0)
    return d.reset_index().rename(columns={"index": "rec_i"})


def fit_decision_model(d: pd.DataFrame, y: np.ndarray) -> HistGradientBoostingClassifier:
    m = d.has_candidate.to_numpy()
    return _hgb(1).fit(d.loc[m, DECISION_FEATURES].to_numpy(np.float32), y[m])


def decision_scores(model, d: pd.DataFrame) -> np.ndarray:
    out = np.zeros(len(d))
    m = d.has_candidate.to_numpy()
    if m.any():
        out[m] = model.predict_proba(d.loc[m, DECISION_FEATURES].to_numpy(np.float32))[:, 1]
    return out


def fit_exists_model(d: pd.DataFrame, has_true: np.ndarray) -> HistGradientBoostingClassifier:
    return _hgb(2).fit(d[EXISTS_FEATURES].to_numpy(np.float32), has_true)


def exists_scores(model, d: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(d[EXISTS_FEATURES].to_numpy(np.float32))[:, 1]
