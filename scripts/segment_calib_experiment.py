import numpy as np
import pandas as pd

from tally.calibration import Isotonic, ece
from tally.routing import AUTO, CostModel, realized_cost, route_analytic

z = np.load("reports/test_scores.npz", allow_pickle=True)
rec = pd.read_parquet("data/derived/settlement_records.parquet")
ca = rec[(rec.settle_date >= "2018-01-01") & (rec.settle_date < "2018-07-01")].reset_index(drop=True)
te = rec[rec.settle_date >= "2018-07-01"].reset_index(drop=True)
assert len(ca) == len(z["p_calib"]) and len(te) == len(z["p"])
def seg(r): return np.where(r.method.to_numpy() != "CREDIT", "non-credit", pd.cut(r.inst_no, [0, 1, 3, 6, 24], labels=["k1", "k2-3", "k4-6", "k7+"]).astype(str))
sc, st = seg(ca), seg(te)
p_new = z["p"].copy()
for g in np.unique(sc):
    m = Isotonic().fit(z["p_calib"][sc == g], z["y_calib"][sc == g])
    p_new[st == g] = m.transform(z["p"][st == g])
y, q, amt, has = z["y"].astype(bool), z["q"], z["amount"], z["has_true"].astype(bool)
cm = CostModel()
for name, pp in (("global", z["p"]), ("per segment", p_new)):
    b = route_analytic(pp, np.maximum(q, pp), amt, cm); a = b == AUTO
    per = {g: round(float((~y[a & (st == g)]).sum() / max((1 - pp[a & (st == g)]).sum(), 1e-9)), 2) for g in np.unique(st)}
    print(f"{name:12s} cost {realized_cost(b, y, has, amt, cm).mean():.4f} auto {a.mean():.4f} wrong {(a & ~y).sum()} "
          f"O/E {(~y[a]).sum() / (1 - pp[a]).sum():.2f} ece {ece(pp, y):.4f} per-seg O/E {per}")
