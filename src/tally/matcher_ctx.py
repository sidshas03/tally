"""What the matcher is allowed to know: ledger orders, public PTAX, public BCB
average MDR. It never sees brand, gross, fee or the truth file."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .derive import ascii_upper
from .reference import MdrTable, Ptax, quarter_key

METHOD_TO_LEDGER = {"CREDIT": "credit_card", "DEBIT": "debit_card", "BOLETO": "boleto"}
FUNCTION = {"CREDIT": "Crédito", "DEBIT": "Débito"}


@dataclass
class Ledger:
    df: pd.DataFrame
    booked: np.ndarray        # datetime64[D], sorted
    expected_brl: np.ndarray  # matcher's BRL estimate of the acquirer-settled amount
    city: np.ndarray


def load_ledger(path: Path, ptax: Ptax) -> Ledger:
    df = pd.read_parquet(path).sort_values("booked_date").reset_index(drop=True)
    booked = df.booked_date.values.astype("datetime64[D]")
    # matcher convention: same-day PTAX (ledger actually used previous business day)
    rate = ptax.rate_on_or_before(booked)
    df["city_norm"] = df.customer_city.map(ascii_upper)
    return Ledger(df, booked, df.expected_usd_cents.to_numpy(float) * rate, df.city_norm.to_numpy())


def anchor_date(rec: pd.DataFrame) -> np.ndarray:
    """Approval date implied by the settlement schedule (before business-day roll)."""
    s = rec.settle_date.values.astype("datetime64[D]")
    days = np.where(rec.method.values == "CREDIT", 30 * rec.inst_no.values, 1)
    return s - days.astype("timedelta64[D]")


def implied_gross_brl(rec: pd.DataFrame, mdr: MdrTable) -> np.ndarray:
    """Matcher's estimate of the whole payment's gross BRL, from one net record."""
    a = pd.to_datetime(anchor_date(rec))
    out = np.empty(len(rec))
    for i, (m, n, net, d) in enumerate(zip(rec.method.values, rec.inst_total.values,
                                           rec.net_brl_cents.values, a, strict=True)):
        f = mdr.rate(quarter_key(d), FUNCTION[m], int(n)) / 100.0 if m in FUNCTION else 0.0
        out[i] = net / (1.0 - f) * n
    return out


def descriptor_city(desc: str) -> str:
    parts = desc.split(" ", 1)
    rest = parts[1] if len(parts) > 1 else ""
    if rest[:1].isdigit() and "/" in rest.split(" ", 1)[0]:
        rest = rest.split(" ", 1)[1] if " " in rest else ""
    return rest.strip()
