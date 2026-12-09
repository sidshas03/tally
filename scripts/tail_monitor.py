"""Tail calibration: observed vs expected wrong auto-matches.

ECE barely moves when p is ~0.998, but the cost of wrong auto-matches scales
with (1 - p), so a 30% relative error there is a 30% error in that cost line.
This is the number to watch in production, from an audit sample of
auto-matches. Also checks what the gap would have cost: route again with
(1 - p) inflated by the observed ratio and compare.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from tally.calibration import cluster_bootstrap
from tally.routing import AUTO, CostModel, realized_cost, route_analytic

R = Path(sys.argv[1])
z = np.load(R / "test_scores.npz", allow_pickle=True)
rec = pd.read_parquet("data/derived/settlement_records.parquet")
rec = rec[rec.settle_date >= "2018-07-01"].reset_index(drop=True)
p, q, y, b = z["p"], z["q"], z["y"].astype(bool), z["bucket"]
auto = b == AUTO


def oe(pp, yy):
    return float((~yy).sum() / max((1 - pp).sum(), 1e-9))


out = {"auto_band": {"records": int(auto.sum()), "observed_wrong": int((auto & ~y).sum()),
                     "expected_wrong": float((1 - p[auto]).sum()), "o_over_e": oe(p[auto], y[auto]),
                     "o_over_e_ci95": cluster_bootstrap(oe, z["clusters"][auto], p[auto], y[auto], B=400)}}

r = rec[auto].assign(p=p[auto], y=y[auto])
r["month"] = r.settle_date.dt.strftime("%Y-%m")
r["inst"] = pd.cut(r.inst_no, [0, 1, 3, 6, 24], labels=["k=1", "k=2-3", "k=4-6", "k=7+"])
for col in ("month", "inst"):
    g = r.groupby(col, observed=True).apply(lambda s: pd.Series({"n": len(s), "obs": int((~s.y).sum()),
                                                                 "exp": float((1 - s.p).sum())}), include_groups=False)
    g["o_over_e"] = g.obs / g.exp
    out[f"by_{col}"] = g.round(3).reset_index().to_dict("records")

# what the miscalibration cost: re-route with (1 - p) scaled by the observed ratio
cm = CostModel()
k = out["auto_band"]["o_over_e"]
p_adj = 1 - np.minimum(1, (1 - p) * k)
b_adj = route_analytic(p_adj, q, z["amount"], cm)
has = z["has_true"].astype(bool)
out["cost_if_corrected"] = {
    "inflation": k,
    "cost_per_record_as_run": float(realized_cost(b, y, has, z["amount"], cm).mean()),
    "cost_per_record_with_inflated_risk": float(realized_cost(b_adj, y, has, z["amount"], cm).mean()),
    "auto_rate_with_inflated_risk": float((b_adj == AUTO).mean()),
    "note": "uses the test-measured ratio, so it is an upper bound on what a monitor-driven fix could recover",
}
(R / "tail_calibration.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out["auto_band"], indent=1))
print(pd.DataFrame(out["by_inst"]).to_string(index=False))
print(pd.DataFrame(out["by_month"]).head(8).to_string(index=False))
print(json.dumps(out["cost_if_corrected"], indent=1))
