"""Berka (PKDD'99) as a control domain.

Standing orders are the expected payments; outgoing remittances ("PREVOD NA
UCET") are what actually left the account. The partner bank/account is hidden
from the matcher; it only becomes the label. Amounts match exactly in this
data, so a sane system should auto-match almost everything and send very
little to review. If it doesn't, the routing layer is too timid.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from tally import calibration as cal
from tally.routing import AUTO, CostModel, realized_cost, route_analytic

D = Path(sys.argv[1])
out = Path(sys.argv[2]) if len(sys.argv) > 2 else None

t = pd.read_csv(D / "trans.asc", sep=";", low_memory=False)
o = pd.read_csv(D / "order.asc", sep=";")
t = t[t.operation == "PREVOD NA UCET"].copy()
t["date"] = pd.to_datetime(t.date.astype(str), format="%y%m%d")
t["k_symbol"] = t.k_symbol.fillna(" ").str.strip()
o["k_symbol"] = o.k_symbol.fillna(" ").str.strip()

truth = t.merge(o[["order_id", "account_id", "bank_to", "account_to"]],
                left_on=["account_id", "bank", "account"], right_on=["account_id", "bank_to", "account_to"],
                how="left")[["trans_id", "order_id"]]
t = t.merge(truth, on="trans_id")

# candidates: every standing order on the same account
pairs = t[["trans_id", "account_id", "amount", "k_symbol", "date", "order_id"]].merge(
    o[["order_id", "account_id", "amount", "k_symbol"]].rename(
        columns={"order_id": "cand", "amount": "o_amount", "k_symbol": "o_k"}),
    on="account_id")
pairs["y"] = (pairs.cand == pairs.order_id).astype(int)
pairs["rel_diff"] = np.abs(pairs.amount - pairs.o_amount) / pairs.o_amount
pairs["k_match"] = (pairs.k_symbol == pairs.o_k).astype(int)
pairs["n_cand"] = pairs.groupby("trans_id").cand.transform("size")
pairs["n_same_amount"] = pairs.groupby(["trans_id", "o_amount"]).cand.transform("size")
F = ["rel_diff", "k_match", "n_cand", "n_same_amount"]

yr = pairs.date.dt.year
tr, ca, te = pairs[yr <= 1996], pairs[yr == 1997], pairs[yr == 1998]
m = LogisticRegression(max_iter=1000).fit(tr[F], tr.y)


def top1(df):
    s = df.assign(s=m.predict_proba(df[F])[:, 1]).sort_values(["trans_id", "s"], ascending=[True, False])
    return s.groupby("trans_id").head(1)


tc, tt = top1(ca), top1(te)
iso = cal.Isotonic().fit(tc.s.to_numpy(), tc.y.to_numpy())
p, y = iso.transform(tt.s.to_numpy()), tt.y.to_numpy()
amt_usd = tt.amount.to_numpy() / 30.0  # CZK, rough 1998 rate; only scales C_wrong's 2% term
cm = CostModel()
b = route_analytic(p, np.ones_like(p), amt_usd, cm)  # every remittance here has a standing order
res = {
    "test_records": int(len(tt)),
    "top1_accuracy": float(y.mean()),
    "ece_quantile15": cal.ece(p, y, 15, "quantile"),
    "auto_rate": float((b == AUTO).mean()),
    "auto_precision": float(y[b == AUTO].mean()),
    "cost_per_record": float(realized_cost(b, y.astype(bool), np.ones(len(y), bool), amt_usd, cm).mean()),
}
print(json.dumps(res, indent=2))
if out:
    out.write_text(json.dumps(res, indent=2))
