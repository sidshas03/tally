"""Blocking + pairwise features.

A candidate is (settlement record, ledger order). Blocking rules were fitted on
the training period only (scripts/lag_study.py):
  * booked_date in [anchor - LAG_MAX, anchor]
  * rho = implied gross / expected BRL in [RHO_LO, RHO_HI], or, for ledger
    orders the checkout recorded as split payments, in [SPLIT_LO, RHO_HI]
  * the record's rail must be one of the order's checkout methods
Kept candidates are capped at TOP_K per record by a cheap prior.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

from .matcher_ctx import METHOD_TO_LEDGER, Ledger, anchor_date, descriptor_city, implied_gross_brl
from .reference import MdrTable

LAG_MAX = 12
RHO_LO, RHO_HI = 0.90, 1.20
SPLIT_LO = 0.05
TOP_K = 40


def generate(rec: pd.DataFrame, L: Ledger, mdr: MdrTable) -> pd.DataFrame:
    rec = rec.reset_index(drop=True)
    anchor = anchor_date(rec)
    implied = implied_gross_brl(rec, mdr)
    lo = np.searchsorted(L.booked, anchor - np.timedelta64(LAG_MAX, "D"), side="left")
    hi = np.searchsorted(L.booked, anchor, side="right")
    methods = L.df.methods.to_numpy()
    max_inst = L.df.max_inst.to_numpy()
    inst_total = rec.inst_total.to_numpy()
    dcity = np.array([descriptor_city(x) for x in rec.descriptor.to_numpy()])
    split = L.df.n_payments.to_numpy() > 1
    exp = L.expected_brl
    out_r, out_l = [], []
    for i in range(len(rec)):
        a, b = lo[i], hi[i]
        if a >= b:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            rho = implied[i] / exp[a:b]
        lower = np.where(split[a:b], SPLIT_LO, RHO_LO)
        ok = (rho >= lower) & (rho <= RHO_HI)
        m = METHOD_TO_LEDGER[rec.method.iat[i]]
        idx = np.nonzero(ok)[0]
        if idx.size == 0:
            continue
        idx = idx[[m in methods[a + j] for j in idx]]
        if idx.size > TOP_K:
            # cheap prior: amount closeness, then penalties for city / instalment disagreement
            city_ok = np.char.startswith(L.city[a + idx].astype(str), dcity[i]) if dcity[i] else np.ones(idx.size, bool)
            inst_ok = max_inst[a + idx] == inst_total[i]
            prior = np.abs(np.log(rho[idx])) + 1.0 * ~city_ok + 0.5 * ~inst_ok
            idx = idx[np.argsort(prior, kind="stable")[:TOP_K]]
        out_r.append(np.full(idx.size, i))
        out_l.append(a + idx)
    if not out_r:
        return pd.DataFrame(columns=["rec_i", "led_i"])
    pairs = pd.DataFrame({"rec_i": np.concatenate(out_r), "led_i": np.concatenate(out_l)})
    return add_features(pairs, rec, L, anchor, implied, dcity)


def add_features(pairs: pd.DataFrame, rec: pd.DataFrame, L: Ledger,
                 anchor: np.ndarray, implied: np.ndarray, dcity: np.ndarray) -> pd.DataFrame:
    r, li = pairs.rec_i.to_numpy(), pairs.led_i.to_numpy()
    d = L.df
    rho = implied[r] / np.maximum(L.expected_brl[li], 1.0)
    f = pd.DataFrame({
        "rec_i": r, "led_i": li,
        "log_rho": np.log(rho),
        "abs_log_rho": np.abs(np.log(rho)),
        "abs_resid_brl": np.abs(implied[r] - L.expected_brl[li]) / 100.0,
        "lag_days": (anchor[r] - L.booked[li]).astype(int),
        "inst_total": rec.inst_total.to_numpy()[r],
        "inst_match": (rec.inst_total.to_numpy()[r] == d.max_inst.to_numpy()[li]).astype(int),
        "split_order": (d.n_payments.to_numpy()[li] > 1).astype(int),
        "has_voucher": (d.voucher_usd_cents.to_numpy()[li] > 0).astype(int),
        "n_items": d.n_items.to_numpy()[li],
        "n_sellers": d.n_sellers.fillna(1).to_numpy()[li],
        "log_amount": np.log1p(implied[r] / 100.0),
        "method_credit": (rec.method.to_numpy()[r] == "CREDIT").astype(int),
        "method_boleto": (rec.method.to_numpy()[r] == "BOLETO").astype(int),
    })
    dc, lc = dcity[r], L.city[li]
    f["city_prefix"] = np.array([bool(a) and b.startswith(a) for a, b in zip(dc, lc, strict=True)], dtype=int)
    f["city_sim"] = np.array([fuzz.partial_ratio(a, b) / 100.0 if a else 0.0 for a, b in zip(dc, lc, strict=True)])
    f["desc_truncated"] = np.array([len(b) > len(a) for a, b in zip(dc, lc, strict=True)], dtype=int)
    g = f.groupby("rec_i")
    f["n_cand"] = g.rec_i.transform("size")
    f["n_cand_city"] = g.city_prefix.transform("sum")
    f["amount_rank"] = g.abs_log_rho.rank(method="min")
    return f


PAIR_FEATURES = ["log_rho", "abs_log_rho", "abs_resid_brl", "lag_days", "inst_total", "inst_match",
                 "split_order", "has_voucher", "n_items", "n_sellers", "log_amount", "method_credit",
                 "method_boleto", "city_prefix", "city_sim", "desc_truncated", "n_cand", "n_cand_city",
                 "amount_rank"]
