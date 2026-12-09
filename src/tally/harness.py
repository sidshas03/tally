"""End-to-end evaluation.

Splits are by settlement date: train < 2018-01-01 <= calib < 2018-07-01 <= test.
Models, calibrators and the empirical thresholds are fitted on train or calib
only; test is scored once.

Test is replayed the way production would see it: payouts in settlement order,
one batch at a time. A ledger slot (order, rail, instalment) counts as taken
only if an earlier decision took it: an auto-match takes the slot it claimed,
a review takes the true slot (the analyst finds it), a reject takes nothing.
Resolving conflicts over the whole test set at once would let a record lose a
slot to one that settles weeks later, which production never knows.
"""
from __future__ import annotations

import json
import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from . import calibration as cal
from .candidates import PAIR_FEATURES, generate
from .matcher_ctx import Ledger, anchor_date, load_ledger
from .model import (
    decision_frame,
    decision_scores,
    exists_scores,
    fit_decision_model,
    fit_exists_model,
    fit_pair_model,
    oof_pair_scores,
)
from .reference import MdrTable, Ptax
from .routing import AUTO, REJECT, REVIEW, CostModel, analytic_thresholds, realized_cost, route_analytic, route_fixed, sweep_fixed

TRAIN_END, CALIB_END = "2018-01-01", "2018-07-01"
Router = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


@dataclass
class Split:
    rec: pd.DataFrame
    pairs: pd.DataFrame
    y_pair: np.ndarray

    @property
    def has_true(self) -> np.ndarray:
        return self.rec.true_ref.notna().to_numpy()

    @property
    def clusters(self) -> np.ndarray:
        # instalments of one payment move together; resample them together
        return self.rec.payment_key.fillna(self.rec.record_id).to_numpy()


@dataclass
class Scored:
    s: Split
    d: pd.DataFrame       # one row per record: its top candidate and competition features
    p_raw: np.ndarray     # stage-2 score for the top candidate
    q_raw: np.ndarray     # match-exists score
    y: np.ndarray         # 1 if the top candidate is the true order
    amount: np.ndarray    # USD at the settlement-date rate


# ---------------------------------------------------------------- data

def make_split(rec: pd.DataFrame, truth: pd.DataFrame, L: Ledger, mdr: MdrTable) -> Split:
    rec = rec.reset_index(drop=True).merge(truth[["record_id", "true_ref", "payment_key", "fee_rate_pct"]],
                                           on="record_id", how="left")
    pairs = generate(rec, L, mdr)
    y = L.df.order_ref.to_numpy()[pairs.led_i.to_numpy()] == rec.true_ref.to_numpy()[pairs.rec_i.to_numpy()]
    return Split(rec, pairs, y.astype(int))


def blocking_stats(s: Split) -> dict:
    kept = (pd.Series(s.y_pair).groupby(s.pairs.rec_i.to_numpy()).max()
            .reindex(range(len(s.rec)), fill_value=0).to_numpy())
    return {"records": len(s.rec), "orphans": int((~s.has_true).sum()), "pairs": len(s.pairs),
            "cands_per_record": len(s.pairs) / len(s.rec), "pair_completeness": float(kept[s.has_true].mean())}


def top1_labels(s: Split, d: pd.DataFrame, L: Ledger) -> np.ndarray:
    li = d.led_i.to_numpy()
    ref = np.where(li >= 0, L.df.order_ref.to_numpy()[np.clip(li, 0, None)], None)
    return (ref == s.rec.true_ref.to_numpy()).astype(int)


def amount_usd(rec: pd.DataFrame, ptax: Ptax) -> np.ndarray:
    return rec.net_brl_cents.to_numpy() / 100.0 / ptax.rate_on_or_before(rec.settle_date.values)


# ---------------------------------------------------------------- models

@dataclass
class Models:
    m1: object
    m2: object
    exists: object


def fit_models(tr: Split, L: Ledger) -> Models:
    log("stage-1 out-of-fold on train")
    groups = tr.clusters[tr.pairs.rec_i.to_numpy()]
    d = decision_frame(tr.pairs, oof_pair_scores(tr.pairs, tr.y_pair, groups), len(tr.rec))
    log("stage-2 and match-exists fit")
    m2 = fit_decision_model(d, top1_labels(tr, d, L))
    ex = fit_exists_model(d, tr.has_true)
    log("stage-1 final fit")
    return Models(fit_pair_model(tr.pairs, tr.y_pair), m2, ex)


def score(models: Models, s: Split, L: Ledger, ptax: Ptax) -> Scored:
    s1 = models.m1.predict_proba(s.pairs[PAIR_FEATURES].to_numpy(np.float32))[:, 1]
    d = decision_frame(s.pairs, s1, len(s.rec))
    return Scored(s, d, decision_scores(models.m2, d), exists_scores(models.exists, d),
                  top1_labels(s, d, L), amount_usd(s.rec, ptax))


def choose_calibrator(sc: Scored) -> tuple[object, dict]:
    """Fit each candidate map on half the calibration payments, keep the one
    with the best log loss on the other half, refit it on all of calib."""
    clu = sc.s.clusters
    uc = np.unique(clu)
    half = set(np.random.default_rng(7).choice(uc, len(uc) // 2, replace=False))
    a = np.array([c in half for c in clu])
    scores = {}
    for C in (cal.Identity, cal.Platt, cal.Isotonic):
        f = C().fit(sc.p_raw[a], sc.y[a])
        scores[C.name] = cal.log_loss(f.transform(sc.p_raw[~a]), sc.y[~a])
    best = {c.name: c for c in (cal.Identity, cal.Platt, cal.Isotonic)}[min(scores, key=scores.get)]
    return best().fit(sc.p_raw, sc.y), scores


# ---------------------------------------------------------------- streaming replay

@dataclass
class Stream:
    lost: np.ndarray
    p: np.ndarray
    q: np.ndarray
    bucket: np.ndarray
    consumed: pd.DataFrame  # slots taken, with the payout sequence number that took them


def replay(sc: Scored, p_pre: np.ndarray, q_pre: np.ndarray, L: Ledger, route: Router,
           post: cal.PostAssignment | None = None) -> Stream:
    rec = sc.s.rec
    refs = L.df.order_ref.to_numpy()
    li = sc.d.led_i.to_numpy()
    method, inst = rec.method.to_numpy(), rec.inst_no.to_numpy()
    true_ref = rec.true_ref.to_numpy()
    n = len(rec)
    lost = np.zeros(n, bool)
    p, q = np.zeros(n), np.zeros(n)
    bucket = np.empty(n, dtype=object)
    taken: set = set()
    log_rows = []
    order = rec.sort_values(["settle_date", "payout_id"]).groupby("payout_id", sort=False).indices
    for seq, (_, idx) in enumerate(order.items()):
        idx = idx[np.argsort(-p_pre[idx], kind="stable")]
        seen = set(taken)
        for i in idx:
            if li[i] < 0:
                continue
            slot = (refs[li[i]], method[i], inst[i])
            lost[i] = slot in seen
            seen.add(slot)
        pb = post.transform(p_pre[idx], lost[idx]) if post is not None else p_pre[idx]
        pb = np.where(li[idx] >= 0, pb, 0.0)
        qb = np.maximum(q_pre[idx], pb)
        bb = route(pb, qb, sc.amount[idx])
        p[idx], q[idx], bucket[idx] = pb, qb, bb
        for i, b in zip(idx, bb, strict=True):
            if b == AUTO:
                slot = (refs[li[i]], method[i], inst[i])
            elif b == REVIEW and isinstance(true_ref[i], str):
                slot = (true_ref[i], method[i], inst[i])
            else:
                continue
            if slot not in taken:
                taken.add(slot)
                log_rows.append((*slot, seq))
    consumed = pd.DataFrame(log_rows, columns=["order_ref", "method", "inst_no", "payout_seq"])
    return Stream(lost, p, q, bucket.astype(str), consumed)


# ---------------------------------------------------------------- metrics

def reliability_table(p, y):
    return [dict(lo=b.lo, hi=b.hi, n=b.n, conf=round(b.conf, 4), acc=round(b.acc, 4),
                 gap=round(b.acc - b.conf, 4)) for b in cal.bins(p, y, 15, "uniform")]


def calib_metrics(p, y, clusters=None):
    m = {"ece_uniform15": cal.ece(p, y, 15, "uniform"), "ece_quantile15": cal.ece(p, y, 15, "quantile"),
         "mce_uniform15": cal.mce(p, y, 15, "uniform"), "brier": cal.brier(p, y),
         "log_loss": cal.log_loss(p, y), "mean_conf": float(np.mean(p)), "accuracy": float(np.mean(y))}
    if clusters is not None:
        for kind in ("uniform", "quantile"):
            m[f"ece_{kind}15_ci95"] = cal.cluster_bootstrap(lambda a, b, k=kind: cal.ece(a, b, 15, k),
                                                            clusters, p, y, B=300)
    return m


def policy_eval(name: str, st: Stream, sc: Scored, cm: CostModel, boot: bool = True) -> dict:
    correct, has_true, b = sc.y.astype(bool), sc.s.has_true, st.bucket
    c = realized_cost(b, correct, has_true, sc.amount, cm)
    auto = b == AUTO
    out = {"policy": name, "total_cost": float(c.sum()), "cost_per_record": float(c.mean()),
           "auto_rate": float(auto.mean()), "review_rate": float((b == REVIEW).mean()),
           "reject_rate": float((b == REJECT).mean()),
           "auto_precision": float(correct[auto].mean()) if auto.any() else None,
           "wrong_auto_count": int((auto & ~correct).sum()),
           "missed_true_in_reject": int(((b == REJECT) & has_true).sum())}
    if boot:
        out["cost_per_record_ci95"] = cal.cluster_bootstrap(
            lambda bb, k, h, a: realized_cost(bb, k, h, a, cm).mean(), sc.s.clusters, b, correct, has_true,
            sc.amount, B=300)
    return out


def naive_baseline(rec: pd.DataFrame, L: Ledger, ptax: Ptax, tol: float, closest: bool = False) -> dict:
    """A rules engine with no fee or FX model: treats net as gross, converts at
    the settlement-date rate, and accepts a candidate within `tol` in the same
    date window (the unique one, or the closest one if closest=True)."""
    anchor = anchor_date(rec)
    lo = np.searchsorted(L.booked, anchor - np.timedelta64(12, "D"), side="left")
    hi = np.searchsorted(L.booked, anchor, side="right")
    usd_total = (rec.net_brl_cents.to_numpy() * rec.inst_total.to_numpy()
                 / ptax.rate_on_or_before(rec.settle_date.values))
    exp = L.df.expected_usd_cents.to_numpy(float)
    refs = L.df.order_ref.to_numpy()
    matched = np.full(len(rec), None, dtype=object)
    for i in range(len(rec)):
        dev = np.abs(usd_total[i] / np.maximum(exp[lo[i]:hi[i]], 1) - 1)
        hit = np.nonzero(dev <= tol)[0]
        if closest and hit.size:
            matched[i] = refs[lo[i] + hit[np.argmin(dev[hit])]]
        elif hit.size == 1:
            matched[i] = refs[lo[i] + hit[0]]
    made = np.array([m is not None for m in matched])
    correct = made & (matched == rec.true_ref.to_numpy())
    return {"match_rate": float(made.mean()), "precision": float(correct.sum() / max(made.sum(), 1)),
            "recall": float(correct.sum() / rec.true_ref.notna().sum())}


# ---------------------------------------------------------------- run

def run(raw: Path, der: Path, out: Path, cm: CostModel | None = None) -> dict:
    cm = cm or CostModel()
    out.mkdir(parents=True, exist_ok=True)
    ptax = Ptax.load(raw / "bcb/ptax_usd_2016_2021.json")
    mdr = MdrTable(raw / "bcb/mdr_from_2016q1.json")
    L = load_ledger(der / "ledger_orders.parquet", ptax)
    rec = pd.read_parquet(der / "settlement_records.parquet")
    truth = pd.read_parquet(der / "truth.parquet")

    sd = rec.settle_date
    S = {}
    for name, part in (("train", rec[sd < TRAIN_END]), ("calib", rec[(sd >= TRAIN_END) & (sd < CALIB_END)]),
                       ("test", rec[sd >= CALIB_END])):
        log(f"candidates for {name}: {len(part)} records")
        S[name] = make_split(part, truth, L, mdr)
    report: dict = {"cost_model": cm.as_dict(), "splits": {k: blocking_stats(v) for k, v in S.items()}}

    models = fit_models(S["train"], L)
    ca, te = score(models, S["calib"], L, ptax), score(models, S["test"], L, ptax)

    pre, sel = choose_calibrator(ca)
    q_cal = cal.Isotonic().fit(ca.q_raw, ca.s.has_true)
    report["calibrator_selection_logloss_on_calib_half_B"] = sel
    report["calibrator_chosen"] = pre.name
    log(f"calibrator chosen: {pre.name}")

    analytic: Router = lambda p, q, a: route_analytic(p, q, a, cm)  # noqa: E731

    # post-assignment calibration is fitted on a calib replay that routes on pre-assignment scores
    p_ca_pre, q_ca_pre = pre.transform(ca.p_raw), q_cal.transform(ca.q_raw)
    st_ca0 = replay(ca, p_ca_pre, q_ca_pre, L, analytic)
    post = cal.PostAssignment().fit(p_ca_pre, ca.y, st_ca0.lost)
    st_ca = replay(ca, p_ca_pre, q_ca_pre, L, analytic, post)

    log("test replay")
    p_te_pre, q_te_pre = pre.transform(te.p_raw), q_cal.transform(te.q_raw)
    st = replay(te, p_te_pre, q_te_pre, L, analytic, post)

    # ---- calibration on test
    y, has_true, clu = te.y, te.s.has_true, te.s.clusters
    win = ~st.lost & (te.d.led_i.to_numpy() >= 0)
    report["test_conflicts"] = {
        "records_losing_slot": int(st.lost.sum()),
        "loser_top1_accuracy": float(y[st.lost].mean()) if st.lost.any() else None,
        "loser_mean_pre_assignment_p": float(p_te_pre[st.lost].mean()) if st.lost.any() else None,
        "winner_top1_accuracy": float(y[win].mean()),
        "winner_mean_pre_assignment_p": float(p_te_pre[win].mean()),
        "ece_quantile15_winners_pre": cal.ece(p_te_pre[win], y[win], 15, "quantile"),
        "ece_quantile15_winners_post": cal.ece(st.p[win], y[win], 15, "quantile"),
    }
    report["test_calibration"] = {
        "stage1_top_prob_raw": calib_metrics(te.d.s1_top.to_numpy(), y),
        "stage2_raw": calib_metrics(te.p_raw, y, clu),
        "stage2_platt": calib_metrics(cal.Platt().fit(ca.p_raw, ca.y).transform(te.p_raw), y),
        "stage2_isotonic": calib_metrics(cal.Isotonic().fit(ca.p_raw, ca.y).transform(te.p_raw), y),
        "final_post_assignment": calib_metrics(st.p, y, clu),
    }
    report["test_calibration_match_exists"] = {"raw": calib_metrics(te.q_raw, has_true),
                                               "final": calib_metrics(st.q, has_true, clu)}
    report["test_reliability_bins"] = {"stage2_raw": reliability_table(te.p_raw, y),
                                       "final": reliability_table(st.p, y)}
    rte = te.s.rec
    report["test_top1"] = {
        "top1_accuracy_all": float(y.mean()),
        "top1_accuracy_matchable": float(y[has_true].mean()),
        "by_method": {m: float(y[(rte.method == m).to_numpy() & has_true].mean()) for m in ("CREDIT", "DEBIT", "BOLETO")},
        "orphans_mean_q": float(st.q[~has_true].mean()),
        "matchable_mean_q": float(st.q[has_true].mean()),
    }

    # ---- threshold math, and the empirical check on calib
    med = float(np.median(te.amount))
    th, th_med = analytic_thresholds(cm, te.amount), analytic_thresholds(cm, med)
    report["threshold_math"] = {
        "expected_cost": {"auto_match": "(1 - p) * C_wrong(a)", "human_review": "C_review", "reject": "q * C_miss"},
        "cut_points": {"t_auto(a)": "1 - C_review / (c0 + lam*a)", "t_reject": "C_review / C_miss",
                       "t_direct(a), if no review band": "C_wrong(a) / (C_wrong(a) + C_miss)"},
        "median_amount_usd": med,
        "at_median": {"C_wrong": float(cm.c_wrong(med)), "t_auto": float(th_med["t_auto"][0]),
                      "t_reject": float(th_med["t_reject"][0]), "review_band": bool(th_med["review_band"][0])},
        "t_auto_quantiles_over_test_amounts": {str(k): float(np.quantile(th["t_auto"], k)) for k in (0.05, 0.5, 0.95, 0.999)},
    }
    sw = sweep_fixed(st_ca.p, st_ca.q, ca.y.astype(bool), ca.s.has_true, ca.amount, cm)
    report["empirical_on_calib"] = {"t_auto": sw["t_auto"], "t_reject": sw["t_reject"],
                                    "cost_per_record": sw["cost"] / len(ca.y)}
    np.save(out / "sweep_surface.npy", sw["surface"])

    # ---- policies, each replayed on its own (slot consumption depends on routing)
    log("policy replays")
    t_a, t_r = sw["t_auto"], sw["t_reject"]
    fixed09: Router = lambda p, q, a: route_fixed(p, 0.9, 0.5)  # noqa: E731
    p_only: Router = lambda p, q, a: route_analytic(p, p, a, cm)  # noqa: E731
    empirical: Router = lambda p, q, a: route_fixed(p, t_a, t_r, q)  # noqa: E731
    st_raw = replay(te, te.p_raw, np.maximum(te.q_raw, te.p_raw), L, analytic)
    st_09 = replay(te, p_te_pre, q_te_pre, L, fixed09, post)
    report["test_policies"] = [
        policy_eval("analytic (amount-aware), calibrated p and q", st, te, cm),
        policy_eval("same, but reject priced with p instead of q", replay(te, p_te_pre, q_te_pre, L, p_only, post), te, cm),
        policy_eval("empirical constant thresholds (fit on calib)", replay(te, p_te_pre, q_te_pre, L, empirical, post), te, cm),
        policy_eval("analytic thresholds on uncalibrated scores", st_raw, te, cm),
        policy_eval("hardcoded 0.9 / 0.5", st_09, te, cm),
        policy_eval("everything to review", Stream(st.lost, st.p, st.q, np.full(len(y), REVIEW), st.consumed), te, cm),
        policy_eval("auto-match every top-1", Stream(st.lost, st.p, st.q,
                    np.where(te.d.led_i.to_numpy() >= 0, AUTO, REJECT), st.consumed), te, cm),
    ]

    log("sensitivity")
    sens = []
    for cw0 in (10, 20, 40, 80, 160, 320):
        cmx = CostModel(cm.c_review, cw0, cm.c_wrong_rate, cm.c_miss)
        rx: Router = lambda p, q, am, c=cmx: route_analytic(p, q, am, c)  # noqa: E731
        a = policy_eval("analytic", replay(te, p_te_pre, q_te_pre, L, rx, post), te, cmx)
        f = policy_eval("fixed 0.9", st_09, te, cmx)
        sens.append({"c_wrong_fixed": cw0, "t_auto_at_median": float(analytic_thresholds(cmx, med)["t_auto"][0]),
                     "analytic_cost_per_record": a["cost_per_record"], "analytic_ci95": a["cost_per_record_ci95"],
                     "fixed_0.9_cost_per_record": f["cost_per_record"], "fixed_0.9_ci95": f["cost_per_record_ci95"],
                     "auto_rate": a["auto_rate"], "auto_precision": a["auto_precision"]})
    report["sensitivity"] = sens

    log("naive baselines")
    report["naive_rules_baseline_test"] = {
        **{f"unique_within_{t}": naive_baseline(rte, L, ptax, t) for t in (0.005, 0.03, 0.05)},
        **{f"closest_within_{t}": naive_baseline(rte, L, ptax, t, closest=True) for t in (0.03, 0.05)}}
    ok = pd.Series((st.bucket == AUTO) & y.astype(bool)).groupby(rte.payout_id.to_numpy()).all()
    report["payout_tieout_test"] = {"payouts": int(len(ok)), "fully_auto_explained": int(ok.sum()),
                                    "records_auto_matched_correct": int(((st.bucket == AUTO) & y.astype(bool)).sum())}
    fee = rte.fee_rate_pct.to_numpy()[(rte.method == "CREDIT").to_numpy()]
    report["fee_rate_actual_pct_test"] = {"mean": float(fee.mean()), "p05": float(np.quantile(fee, 0.05)),
                                          "p95": float(np.quantile(fee, 0.95))}

    with open(out / "models.pkl", "wb") as f:
        pickle.dump({"stage1": models.m1, "stage2": models.m2, "calibrator": pre, "post_calibrator": post,
                     "exists_model": models.exists, "exists_calibrator": q_cal, "cost_model": cm.as_dict()}, f)
    # slots taken during the test replay, so the demo can show a payout with
    # the state production would have had when that payout arrived
    st.consumed.to_parquet(out / "test_consumed_slots.parquet", index=False)
    np.savez(out / "test_scores.npz", p=st.p, q=st.q, p_pre=p_te_pre, lost=st.lost, p_raw=te.p_raw,
             s1_top=te.d.s1_top.to_numpy(), y=y, has_true=has_true, amount=te.amount, clusters=clu,
             bucket=st.bucket, p_calib=st_ca.p, q_calib=st_ca.q, y_calib=ca.y)
    (out / "report.json").write_text(json.dumps(report, indent=2, default=float))
    log("done")
    return report
