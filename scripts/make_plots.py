"""Static figures for the README. Reads reports/report.json + test_scores.npz."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tally import calibration as cal
from tally.routing import CostModel

R = Path(sys.argv[1])
rep = json.loads((R / "report.json").read_text())
z = np.load(R / "test_scores.npz", allow_pickle=True)

BLUE, ORANGE, TEXT, TEXT2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.8, "figure.facecolor": "white", "axes.facecolor": "white"})

# 1. reliability. Left: equal-width bins, point area by count. Right: equal-mass
# bins inside p > 0.9, where 95% of the records and all the routing decisions are.
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
series = ((z["p_raw"], "stage-2 raw", ORANGE, "s"), (z["p"], "final (post-assignment)", BLUE, "o"))
ax = axes[0]
ax.plot([0, 1], [0, 1], color=TEXT2, lw=1, ls="--", label="perfect calibration")
nmax = max(b.n for p_, *_ in series for b in cal.bins(p_, z["y"], 15, "uniform"))
for p_, name, c, mk in series:
    bs = cal.bins(p_, z["y"], 15, "uniform")
    ax.plot([b.conf for b in bs], [b.acc for b in bs], color=c, lw=2, label=name, zorder=2)
    ax.scatter([b.conf for b in bs], [b.acc for b in bs], s=[16 + 220 * np.sqrt(b.n / nmax) for b in bs],
               color=c, marker=mk, edgecolor="white", linewidth=1.5, zorder=3)
ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
ax.set_xlabel("mean predicted p (bin)"); ax.set_ylabel("share correct (bin)")
ax.set_title("Test reliability, 15 equal-width bins", loc="left", color=TEXT)
ax.legend(frameon=False, loc="upper left")
ax = axes[1]
ax.plot([0.9, 1], [0.9, 1], color=TEXT2, lw=1, ls="--")
for p_, name, c, mk in series:
    m = p_ > 0.9
    bs = cal.bins(p_[m], z["y"][m], 12, "quantile")
    ax.plot([b.conf for b in bs], [b.acc for b in bs], color=c, lw=2, marker=mk, ms=6, label=name)
ax.set_xlim(0.9, 1.0); ax.set_ylim(0.9, 1.0)
ax.set_xlabel("mean predicted p (bin)"); ax.set_ylabel("share correct (bin)")
ax.set_title("Zoom on p > 0.9, 12 equal-mass bins", loc="left", color=TEXT)
fig.tight_layout(); fig.savefig(R / "reliability.png", dpi=150); plt.close(fig)

# 2. cost vs t_auto on the calibration split (t_reject fixed at its optimum)
cm = CostModel(**rep["cost_model"])
pc, yc = z["p_calib"], z["y_calib"].astype(bool)
grid = np.linspace(0.5, 1.0, 251)
tr = rep["empirical_on_calib"]["t_reject"]
# calib amounts/has_true are not stored; use the sweep surface instead
surf = np.load(R / "sweep_surface.npy")
g = np.linspace(0, 1, surf.shape[0])
j = int(np.argmin(np.abs(g - tr)))
cost_row = surf[:, j] / len(pc)
fig, ax = plt.subplots(figsize=(7.5, 4.2))
m = g >= 0.5
ax.plot(g[m], cost_row[m], color=BLUE, lw=2)
ta_an = rep["threshold_math"]["at_median"]["t_auto"]
ta_emp = rep["empirical_on_calib"]["t_auto"]
ax.axvline(ta_an, color=TEXT2, lw=1, ls="--")
ax.axvline(0.9, color=ORANGE, lw=1, ls=":")
top = cost_row[m].max()
ax.text(ta_an - 0.004, top, f"analytic t_auto at median amount = {ta_an:.3f}", color=TEXT, fontsize=9, va="top", ha="right")
ax.text(0.9 - 0.004, top * 0.90, "hardcoded 0.9", color=TEXT, fontsize=9, va="top", ha="right")
k = int(np.argmin(np.abs(g - ta_emp)))
ax.annotate(f"empirical optimum = {ta_emp:.3f}", (ta_emp, cost_row[k]), xytext=(-40, 28),
            textcoords="offset points", ha="right", color=TEXT, fontsize=9,
            arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8))
ax.set_xlabel("auto-match threshold t_auto (t_reject fixed at %.3f)" % tr)
ax.set_ylabel("realized cost per record, USD")
ax.set_title("Calibration split: cost as a function of the auto threshold", loc="left", color=TEXT)
fig.tight_layout(); fig.savefig(R / "cost_vs_threshold.png", dpi=150); plt.close(fig)

# 3. sensitivity: cost per record, analytic policy vs hardcoded 0.9, across C_wrong
s = rep["sensitivity"]
x = [r["c_wrong_fixed"] / cm.c_review for r in s]
fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.plot(x, [r["analytic_cost_per_record"] for r in s], color=BLUE, lw=2, marker="o", ms=6, label="cost-derived threshold")
ax.plot(x, [r["fixed_0.9_cost_per_record"] for r in s], color=ORANGE, lw=2, marker="s", ms=6, label="hardcoded 0.9")
for xi, r in zip(x, s):
    ax.annotate(f"t={r['t_auto_at_median']:.3f}", (xi, r["analytic_cost_per_record"]), xytext=(0, -14),
                textcoords="offset points", ha="center", fontsize=8, color=TEXT2)
ax.set_ylim(0, None)
ax.set_xscale("log"); ax.set_xticks(x); ax.set_xticklabels([f"{v:.0f}x" for v in x])
ax.set_xlabel("cost ratio: wrong auto-match fixed cost / review cost")
ax.set_ylabel("test cost per record, USD")
ax.set_title("Test split: what the threshold costs as the cost ratio changes", loc="left", color=TEXT)
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(R / "sensitivity.png", dpi=150); plt.close(fig)
print("wrote plots")
