"""Derive the two reconciliation inputs from the real Olist tables.

Ledger (merchant books, USD functional currency)
    One line per real order item (price + freight), plus one line per real
    voucher redemption (negative). Booked at the order purchase timestamp,
    converted at the PTAX sell rate of the previous business day.

Settlement feed (acquirer, BRL)
    One record per settled instalment of each real card/boleto payment.
    * credit card: payment split into n instalments, instalment k settles on
      the first business day on/after approved_date + 30*k (Brazilian D+30
      per parcela). Fee = BCB average MDR of a card brand drawn from BCB's
      real brand mix for that quarter and instalment bucket. The draw is
      seeded by a hash of the payment id, so the feed is reproducible.
    * debit card: one record, D+1 business day, BCB debit MDR.
    * boleto: one record, D+1 business day, no fee (BCB has no boleto fee
      data; we do not invent one).
    * voucher: internal, never settles.
    Records are grouped into payouts by (settlement date, rail).

What is real: every order, item, payment, amount, instalment count, timestamp,
city, PTAX rate, MDR rate and brand share. What is derived: the instalment
schedule rule, the brand draw, the payout grouping, and the 22-char text field.
The merchant order reference is never written to the feed; truth lives in a
separate file the matcher does not read.
"""
from __future__ import annotations

import hashlib
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .money import split_cents, to_cents
from .reference import MdrTable, Ptax, quarter_key

DESCRIPTOR_LEN = 22  # card/statement descriptor limit used by card networks


def _h(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def _u01(s: str) -> float:
    return int(_h(s)[:12], 16) / float(16**12)


def order_ref(order_id: str) -> str:
    return "SO-" + _h("ref:" + order_id)[:10].upper()


def ascii_upper(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return " ".join(s.upper().split())


@dataclass
class Derived:
    ledger_lines: pd.DataFrame
    ledger_orders: pd.DataFrame
    records: pd.DataFrame
    payouts: pd.DataFrame
    truth: pd.DataFrame


def derive(raw: Path, ptax: Ptax, mdr: MdrTable) -> Derived:
    o = pd.read_csv(raw / "olist" / "olist_orders_dataset.csv",
                    parse_dates=["order_purchase_timestamp", "order_approved_at"])
    it = pd.read_csv(raw / "olist" / "olist_order_items_dataset.csv")
    pay = pd.read_csv(raw / "olist" / "olist_order_payments_dataset.csv")
    cust = pd.read_csv(raw / "olist" / "olist_customers_dataset.csv")
    prod = pd.read_csv(raw / "olist" / "olist_products_dataset.csv")
    sellers = pd.read_csv(raw / "olist" / "olist_sellers_dataset.csv")

    o = o.merge(cust[["customer_id", "customer_city", "customer_state"]], on="customer_id", how="left")
    o["booked_date"] = o.order_purchase_timestamp.dt.normalize().values.astype("datetime64[D]")
    o["ref"] = o.order_id.map(order_ref)
    rate_book = pd.Series(ptax.rate_prev_business_day(o.booked_date.values), index=o.order_id)

    # ---------------- ledger lines ----------------
    it = it.merge(prod[["product_id", "product_category_name"]], on="product_id", how="left")
    it = it.merge(sellers[["seller_id", "seller_city", "seller_state"]], on="seller_id", how="left")
    it = it[it.order_id.isin(o.order_id)]
    brl = to_cents(it.price.values + it.freight_value.values)
    it_lines = pd.DataFrame({
        "line_id": [f"LI-{_h(a + ':' + str(b))[:12].upper()}" for a, b in zip(it.order_id, it.order_item_id, strict=True)],
        "order_id": it.order_id.values,
        "kind": "item",
        "amount_usd_cents": to_cents(brl / 100.0 / rate_book.loc[it.order_id].values),
        "seller_id": it.seller_id.str[:8].values,
        "category": it.product_category_name.fillna("unknown").values,
        "seller_city": it.seller_city.values,
    })
    v = pay[(pay.payment_type == "voucher") & pay.order_id.isin(it.order_id)]
    v_lines = pd.DataFrame({
        "line_id": [f"VC-{_h(a + ':' + str(b))[:12].upper()}" for a, b in zip(v.order_id, v.payment_sequential, strict=True)],
        "order_id": v.order_id.values,
        "kind": "voucher",
        "amount_usd_cents": -to_cents(v.payment_value.values / rate_book.loc[v.order_id].values),
        "seller_id": "", "category": "voucher", "seller_city": "",
    })
    lines = pd.concat([it_lines, v_lines], ignore_index=True)

    # ---------------- ledger order headers (merchant checkout metadata) ----------------
    nonv = pay[pay.payment_type.isin(["credit_card", "debit_card", "boleto"])]
    meta = nonv.groupby("order_id").agg(
        methods=("payment_type", lambda s: "+".join(sorted(set(s)))),
        max_inst=("payment_installments", "max"),
        n_payments=("payment_sequential", "nunique"),
    )
    agg = lines.groupby("order_id").agg(
        items_usd_cents=("amount_usd_cents", lambda s: int(s[s > 0].sum())),
        voucher_usd_cents=("amount_usd_cents", lambda s: int(-s[s < 0].sum())),
        n_items=("kind", lambda s: int((s == "item").sum())),
    )
    nsell = it.groupby("order_id").seller_id.nunique().rename("n_sellers")
    ho = o.set_index("order_id")[["ref", "order_purchase_timestamp", "booked_date",
                                  "customer_city", "customer_state"]]
    orders = agg.join(nsell).join(meta).join(ho, how="inner").reset_index()
    orders["methods"] = orders["methods"].fillna("voucher")
    orders["max_inst"] = orders["max_inst"].fillna(0).astype(int)
    orders["n_payments"] = orders["n_payments"].fillna(0).astype(int)
    orders["expected_usd_cents"] = orders.items_usd_cents - orders.voucher_usd_cents
    lines = lines.merge(o[["order_id", "ref"]], on="order_id").drop(columns="order_id")
    lines = lines.rename(columns={"ref": "order_ref"})
    ledger_orders = orders.rename(columns={"ref": "order_ref"}).drop(columns="order_id")

    # ---------------- settlement records ----------------
    p = nonv.merge(o[["order_id", "order_approved_at", "customer_city", "customer_state"]],
                   on="order_id", how="inner")
    p = p[p.order_approved_at.notna() & (p.payment_value > 0)]
    rows = []
    for r in p.itertuples(index=False):
        appr = r.order_approved_at.normalize()
        q = quarter_key(appr)
        pid = f"{r.order_id}:{r.payment_sequential}"
        city = ascii_upper(r.customer_city)
        total = int(to_cents(r.payment_value))
        if r.payment_type == "credit_card":
            n = max(1, int(r.payment_installments))
            rates, w = mdr.brand_rates(q, "Crédito", n)
            brand_i = int(np.searchsorted(np.cumsum(w), _u01("brand:" + pid), side="right"))
            rate = rates[min(brand_i, len(rates) - 1)]
            parts = split_cents(total, n)
            for k, gross in enumerate(parts, start=1):
                due = (appr + pd.Timedelta(days=30 * k)).to_datetime64().astype("datetime64[D]")
                rows.append((pid, r.order_id, "CREDIT", k, n, gross, rate, due, city))
        elif r.payment_type == "debit_card":
            rates, w = mdr.brand_rates(q, "Débito", 1)
            brand_i = int(np.searchsorted(np.cumsum(w), _u01("brand:" + pid), side="right"))
            due = (appr + pd.Timedelta(days=1)).to_datetime64().astype("datetime64[D]")
            rows.append((pid, r.order_id, "DEBIT", 1, 1, total, rates[min(brand_i, len(rates) - 1)], due, city))
        else:
            due = (appr + pd.Timedelta(days=1)).to_datetime64().astype("datetime64[D]")
            rows.append((pid, r.order_id, "BOLETO", 1, 1, total, 0.0, due, city))
    rec = pd.DataFrame(rows, columns=["payment_key", "order_id", "method", "inst_no", "inst_total",
                                      "gross_brl_cents", "fee_rate_pct", "due", "city"])
    rec["settle_date"] = ptax.next_business_day(rec.due.values.astype("datetime64[D]"))
    rec["fee_brl_cents"] = to_cents(rec.gross_brl_cents.values * rec.fee_rate_pct.values / 10000.0)
    rec["net_brl_cents"] = rec.gross_brl_cents - rec.fee_brl_cents
    label = np.where(rec.method == "BOLETO", "BOLETO ", "CARTAO ")
    inst = np.where(rec.inst_total > 1, rec.inst_no.astype(str) + "/" + rec.inst_total.astype(str) + " ", "")
    rec["descriptor"] = [(a + b + c)[:DESCRIPTOR_LEN] for a, b, c in zip(label, inst, rec.city, strict=True)]
    rec = rec.sort_values(["settle_date", "method", "payment_key", "inst_no"]).reset_index(drop=True)
    rec["record_id"] = [f"ST-{i:07d}" for i in range(len(rec))]
    rail = np.where(rec.method == "BOLETO", "BOLETO", "CARD")
    rec["payout_id"] = ["PO-" + str(d)[:10].replace("-", "") + "-" + r for d, r in zip(rec.settle_date, rail, strict=True)]

    # truth: record -> merchant order ref, or None if the merchant ledger has no such order
    known = set(ledger_orders.order_ref)
    rec["true_ref"] = rec.order_id.map(order_ref)
    rec.loc[~rec.true_ref.isin(known), "true_ref"] = None
    truth = rec[["record_id", "true_ref", "payment_key", "fee_brl_cents", "fee_rate_pct"]].copy()

    payouts = rec.groupby("payout_id").agg(settle_date=("settle_date", "first"),
                                           amount_brl_cents=("net_brl_cents", "sum"),
                                           n_records=("record_id", "size")).reset_index()
    records = rec[["record_id", "payout_id", "settle_date", "method", "inst_no", "inst_total",
                   "net_brl_cents", "descriptor"]].copy()
    return Derived(lines, ledger_orders, records, payouts, truth)


def save(d: Derived, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    d.ledger_lines.to_parquet(out / "ledger_lines.parquet", index=False)
    d.ledger_orders.to_parquet(out / "ledger_orders.parquet", index=False)
    d.records.to_parquet(out / "settlement_records.parquet", index=False)
    d.payouts.to_parquet(out / "payouts.parquet", index=False)
    d.truth.to_parquet(out / "truth.parquet", index=False)
