import numpy as np
import pandas as pd

from tally.allocate import _pro_rata, journal_entry
from tally.money import split_cents, to_cents


def test_split_cents_sums_and_puts_remainder_first():
    parts = split_cents(1001, 3)
    assert sum(parts) == 1001 and parts == [335, 333, 333]


def test_to_cents_half_away_from_zero():
    assert to_cents(0.005) == 1 and to_cents(-0.005) == -1 and to_cents(1.234) == 123


def test_pro_rata_exact():
    for total in [0, 1, 99, 10_001]:
        parts = _pro_rata(total, np.array([1.0, 2.0, 3.0]))
        assert sum(parts) == total


def test_journal_entry_balances_and_is_partial():
    items = pd.DataFrame({"line_id": ["A", "B"], "kind": ["item", "item"],
                          "amount_usd_cents": [3000, 1000]})
    rec = {"net_brl_cents": 4890, "inst_total": 4, "inst_no": 2}
    lines = journal_entry(rec, {"expected_usd_cents": 4000}, items, fee_rate=0.022, rate_settle=3.9)
    dr = sum(x["debit"] for x in lines)
    cr = sum(x["credit"] for x in lines)
    assert dr == cr
    relieved = sum(x["credit"] for x in lines if x["account"] == "receivable")
    assert relieved == 1000  # one quarter of the order: a partial allocation
