import sys

import numpy as np
import pandas as pd

z = np.load("reports/test_scores.npz", allow_pickle=True)
rec = pd.read_parquet("data/derived/settlement_records.parquet")
rec = rec[rec.settle_date >= "2018-07-01"].reset_index(drop=True)
rec = rec.assign(p=z["p"], y=z["y"].astype(bool), b=z["bucket"])
pid = sys.argv[1]
one = rec[rec.payout_id == pid]
auto = one.b == "auto_match"
print(pid, one.b.value_counts().to_dict(), "wrong autos", int((auto & ~one.y).sum()),
      "expected wrong autos", round(float((1 - one.p[auto]).sum()), 2))
# across all payouts: observed vs expected wrong autos, to see if this one is an outlier
rec["auto"] = rec.b == "auto_match"
g = rec[rec.auto].groupby("payout_id").agg(obs=("y", lambda s: int((~s).sum())), exp=("p", lambda s: float((1 - s).sum())), n=("y", "size"))
print("payouts with >=200 autos:", (g.n >= 200).sum(), " total obs/exp wrong autos:", g.obs.sum(), round(g.exp.sum(), 1))
big = g[g.n >= 150]
print("share of payouts (n>=150) with obs >= 4:", round((big.obs >= 4).mean(), 3), " mean obs", round(big.obs.mean(), 2), " mean exp", round(big.exp.mean(), 2))
