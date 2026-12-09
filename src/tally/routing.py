"""Cost-based routing.

Two calibrated probabilities per settlement record:

    p = P(the proposed ledger order is the right one)
    q = P(the record has a right ledger order at all)    q >= p

They matter for different mistakes. Auto-matching is only wrong if the
proposal is wrong; rejecting is only wrong if a match exists somewhere,
even when it isn't the one we proposed. Pricing rejects with p (the first
version of this file did) rejects records whose true order was simply the
runner-up, and on the test split that cost more than it saved.

    E[auto_match]   = (1 - p) * C_wrong(a),   C_wrong(a) = c0 + lam * a
    E[human_review] = C_review                 (the analyst finds the right order)
    E[reject]       = q * C_miss

Route to the cheapest. Holding the other score at its usual value (q ~ 1
for auto vs review, p small for reject vs review), the cut points are

    auto   iff  p > 1 - C_review / C_wrong(a)  = t_auto(a)
    reject iff  q < C_review / C_miss          = t_reject

and when t_reject >= t_auto there is no review band: auto iff
p > C_wrong / (C_wrong + C_miss). All of this assumes p and q are
calibrated, which the harness checks before trusting it.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

AUTO, REVIEW, REJECT = "auto_match", "human_review", "reject"


@dataclass(frozen=True)
class CostModel:
    c_review: float = 3.00        # ~2.5 analyst-minutes at a $72/h loaded rate
    c_wrong_fixed: float = 40.0   # finding and reversing misapplied cash later, ~30 min + rework
    c_wrong_rate: float = 0.02    # plus 2% of the amount at risk (write-off / dispute exposure)
    c_miss: float = 9.00          # an unmatched item ages in the exceptions queue

    def c_wrong(self, amount_usd):
        return self.c_wrong_fixed + self.c_wrong_rate * np.asarray(amount_usd, float)

    def as_dict(self):
        return asdict(self)


def analytic_thresholds(cm: CostModel, amount_usd) -> dict:
    cw = cm.c_wrong(np.atleast_1d(np.asarray(amount_usd, float)))
    t_auto = 1.0 - cm.c_review / cw
    t_reject = cm.c_review / cm.c_miss
    return {"t_auto": t_auto, "t_reject": np.full_like(t_auto, t_reject),
            "t_direct": cw / (cw + cm.c_miss), "review_band": t_reject < t_auto}


def expected_costs(p, q, amount_usd, cm: CostModel) -> np.ndarray:
    p, q = np.asarray(p, float), np.asarray(q, float)
    return np.stack([(1 - p) * cm.c_wrong(amount_usd), np.full_like(p, cm.c_review), q * cm.c_miss])


def route_analytic(p, q, amount_usd, cm: CostModel) -> np.ndarray:
    # ties go to the earlier option: auto, then review, then reject
    return np.array([AUTO, REVIEW, REJECT])[np.argmin(expected_costs(p, q, amount_usd, cm), axis=0)]


def route_fixed(p, t_auto: float, t_reject: float, q=None) -> np.ndarray:
    """Constant thresholds. Rejects on q when given, else on p (the naive habit)."""
    p = np.asarray(p, float)
    r = p if q is None else np.asarray(q, float)
    return np.where(p >= t_auto, AUTO, np.where(r < t_reject, REJECT, REVIEW))


def realized_cost(bucket, correct, has_true, amount_usd, cm: CostModel) -> np.ndarray:
    """What the policy actually cost, given the labels."""
    bucket = np.asarray(bucket)
    correct, has_true = np.asarray(correct, bool), np.asarray(has_true, bool)
    cw = cm.c_wrong(amount_usd)
    c = np.zeros(len(bucket))
    wrong_auto = (bucket == AUTO) & ~correct
    c[wrong_auto] = cw[wrong_auto]
    c[bucket == REVIEW] = cm.c_review
    c[(bucket == REJECT) & has_true] = cm.c_miss
    return c


def sweep_fixed(p, q, correct, has_true, amount_usd, cm: CostModel, grid=None):
    """Exhaustive search over constant thresholds (auto on p, reject on q).

    For each t_auto, the rows below it are either reviewed or rejected;
    sorting those by q and taking prefix sums prices every t_reject at once.
    Used on the calibration split as a check on the analytic thresholds.
    """
    grid = np.linspace(0, 1, 401) if grid is None else np.asarray(grid)
    p, q = np.asarray(p, float), np.asarray(q, float)
    cw = cm.c_wrong(np.asarray(amount_usd, float))
    wrong = np.where(~np.asarray(correct, bool), cw, 0.0)
    miss = np.where(np.asarray(has_true, bool), cm.c_miss, 0.0)
    surface = np.empty((len(grid), len(grid)))
    best = (np.inf, None, None)
    for i, ta in enumerate(grid):
        above = p >= ta
        below_q = np.sort(q[~above])
        below_miss = miss[~above][np.argsort(q[~above], kind="stable")]
        miss_prefix = np.concatenate([[0.0], np.cumsum(below_miss)])
        kr = np.searchsorted(below_q, grid, side="left")  # rejected = q < t_reject
        cost = wrong[above].sum() + miss_prefix[kr] + cm.c_review * (len(below_q) - kr)
        surface[i] = cost
        j = int(np.argmin(cost))
        if cost[j] < best[0]:
            best = (float(cost[j]), float(ta), float(grid[j]))
    return {"cost": best[0], "t_auto": best[1], "t_reject": best[2], "grid": grid, "surface": surface}
