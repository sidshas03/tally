import numpy as np
import pandas as pd

from tally.routing import AUTO, CostModel, route_analytic

z = np.load("reports/test_scores.npz", allow_pickle=True)
rec = pd.read_parquet("data/derived/settlement_records.parquet")
rec = rec[rec.settle_date >= "2018-07-01"].reset_index(drop=True)
assert len(rec) == len(z["p"])
b = route_analytic(z["p"], z["q"], z["amount"], CostModel())
rec = rec.assign(p=z["p"], y=z["y"].astype(bool), auto=(b == AUTO))
one = rec[rec.payout_id == "PO-20181018-CARD"]
print("harness on this payout: autos", one.auto.sum(), "wrong autos", (one.auto & ~one.y).sum())
for id_ in ["ST-0259402", "ST-0259512", "ST-0259549", "ST-0259607"]:
    r = one[one.record_id == id_].iloc[0]; print(id_, round(r.p, 4), r.y)
rec["month"] = rec.settle_date.dt.to_period("M")
g = rec[rec.auto].groupby("month").agg(n=("y", "size"), prec=("y", "mean"), mean_p=("p", "mean"))
print(g.round(4).to_string())
