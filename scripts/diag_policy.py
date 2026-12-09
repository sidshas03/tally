import numpy as np

from tally import calibration as cal
from tally.routing import CostModel, realized_cost, route_analytic, route_fixed

z = np.load("reports/test_scores.npz", allow_pickle=True)
p, y, h, a = z["p"], z["y"].astype(bool), z["has_true"].astype(bool), z["amount"]
print("low-end bins (test):")
for b in cal.bins(p, y, 15, "uniform")[:6]: print(f"  [{b.lo:.3f},{b.hi:.3f}) n={b.n} conf={b.conf:.3f} acc={b.acc:.3f}")
print("orphans among p<0.333:", (~h[p < 1/3]).mean().round(3), "n", (p < 1/3).sum())
for cw in [40, 80]:
    cm = CostModel(3.0, cw, 0.02, 9.0)
    ba, bf = route_analytic(p, a, cm), route_fixed(p, 0.9, 0.5)
    ca, cf = realized_cost(ba, y, h, a, cm), realized_cost(bf, y, h, a, cm)
    d = ba != bf
    print(f"cw={cw}: differing records {d.sum()}, analytic cost on them {ca[d].sum():.0f}, fixed {cf[d].sum():.0f}")
    for lo, hi in [(0, 1/3), (1/3, .5), (.5, .9), (.9, 1)]:
        m = d & (p >= lo) & (p < hi)
        if m.any(): print(f"   p in [{lo:.2f},{hi:.2f}): n={m.sum()} acc={y[m].mean():.3f} has_true={h[m].mean():.3f} analytic={ca[m].sum():.0f} fixed={cf[m].sum():.0f}")
print("--- totals without slot-conflict adjustment")
for cw in [10, 40, 80, 320]:
    cm = CostModel(3.0, cw, 0.02, 9.0)
    print(cw, "analytic", realized_cost(route_analytic(p, a, cm), y, h, a, cm).mean().round(4),
          "fixed0.9", realized_cost(route_fixed(p, 0.9, 0.5), y, h, a, cm).mean().round(4))
