"""Turn an accepted match into a balanced journal entry (USD, integer cents).

For settlement record r (net BRL, instalment k of n) matched to ledger order o:

    cash received (Dr)       = net_brl / PTAX(settle_date)
    fee expense (Dr)         = estimated fee at the BCB average MDR, in USD
    receivable relieved (Cr) = this instalment's share of o's expected USD,
                               spread over o's item lines pro rata (this is
                               the partial allocation)
    FX gain/loss             = whatever balances the entry

The fee estimate uses the public average, so a brand-specific difference in
the real fee lands in FX gain/loss. That's acceptable: it's small (measured
in the report) and both lines go to P&L.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .money import split_cents, to_cents


def journal_entry(record: dict, order: dict, item_lines: pd.DataFrame, fee_rate: float,
                  rate_settle: float) -> list[dict]:
    net_brl = record["net_brl_cents"] / 100.0
    gross_brl = net_brl / (1.0 - fee_rate)
    cash = int(to_cents(net_brl / rate_settle))
    fee = int(to_cents((gross_brl - net_brl) / rate_settle))
    n, k = int(record["inst_total"]), int(record["inst_no"])
    expected = int(order["expected_usd_cents"])
    relieved = split_cents(expected, n)[k - 1]
    items = item_lines[item_lines.kind == "item"].sort_values("line_id")
    weights = items.amount_usd_cents.to_numpy(float)
    parts = _pro_rata(relieved, weights)
    lines = [{"account": "cash", "line_id": None, "debit": cash, "credit": 0},
             {"account": "fee_expense", "line_id": None, "debit": fee, "credit": 0}]
    for lid, amt in zip(items.line_id, parts, strict=True):
        lines.append({"account": "receivable", "line_id": lid, "debit": 0, "credit": int(amt)})
    diff = sum(x["debit"] for x in lines) - sum(x["credit"] for x in lines)
    lines.append({"account": "fx_gain_loss", "line_id": None,
                  "debit": max(-diff, 0), "credit": max(diff, 0)})
    return lines


def _pro_rata(total: int, weights: np.ndarray) -> list[int]:
    """Largest-remainder allocation: integer parts that sum exactly to total."""
    if len(weights) == 0:
        return []
    w = weights / weights.sum() if weights.sum() > 0 else np.full(len(weights), 1 / len(weights))
    raw = total * w
    base = np.floor(raw).astype(np.int64)
    rem = int(total - base.sum())
    order = np.argsort(-(raw - base), kind="stable")
    base[order[:rem]] += 1
    return base.tolist()
