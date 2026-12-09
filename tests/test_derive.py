"""Contract tests on the derived feed. Skipped until `tally build` has run."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tally.matcher_ctx import descriptor_city
from tally.money import to_cents
from tally.reference import Ptax

ROOT = Path(__file__).resolve().parents[1]
DER, RAW = ROOT / "data/derived", ROOT / "data/raw"
needs_data = pytest.mark.skipif(not (DER / "settlement_records.parquet").exists(), reason="run `tally build` first")


def test_descriptor_city_strips_rail_and_instalment():
    assert descriptor_city("CARTAO 3/10 SAO PAULO") == "SAO PAULO"
    assert descriptor_city("BOLETO RIO DE JANEIRO") == "RIO DE JANEIRO"
    assert descriptor_city("CARTAO 10/10 SAO JOSE") == "SAO JOSE"


@pytest.fixture(scope="module")
def feed():
    rec = pd.read_parquet(DER / "settlement_records.parquet")
    truth = pd.read_parquet(DER / "truth.parquet")
    return rec, truth


@needs_data
def test_feed_does_not_leak_the_join_key(feed):
    rec, _ = feed
    assert not {"order_id", "order_ref", "true_ref", "payment_key", "fee_brl_cents"} & set(rec.columns)


@needs_data
def test_instalments_sum_back_to_the_real_payment(feed):
    rec, truth = feed
    m = rec.merge(truth, on="record_id")
    gross = (m.net_brl_cents + m.fee_brl_cents).groupby(m.payment_key).sum()
    pay = pd.read_csv(RAW / "olist/olist_order_payments_dataset.csv")
    pay["payment_key"] = pay.order_id + ":" + pay.payment_sequential.astype(str)
    want = pd.Series(to_cents(pay.payment_value.to_numpy()), index=pay.payment_key)
    assert (gross == want.loc[gross.index]).all()


@needs_data
def test_payouts_tie_to_their_records(feed):
    rec, _ = feed
    pay = pd.read_parquet(DER / "payouts.parquet").set_index("payout_id")
    sums = rec.groupby("payout_id").net_brl_cents.sum()
    assert (pay.amount_brl_cents.loc[sums.index] == sums).all()


@needs_data
def test_settlement_dates_are_brazilian_business_days(feed):
    rec, _ = feed
    ptax = Ptax.load(RAW / "bcb/ptax_usd_2016_2021.json")
    assert np.isin(rec.settle_date.values.astype("datetime64[D]"), ptax.dates).all()


@needs_data
def test_ledger_lines_sum_to_order_headers():
    lines = pd.read_parquet(DER / "ledger_lines.parquet")
    orders = pd.read_parquet(DER / "ledger_orders.parquet").set_index("order_ref")
    net = lines.groupby("order_ref").amount_usd_cents.sum()
    assert (orders.expected_usd_cents.loc[net.index] == net).all()
