import sys
from pathlib import Path

import numpy as np
import pandas as pd

from tally.matcher_ctx import anchor_date, implied_gross_brl, load_ledger
from tally.reference import MdrTable, Ptax

raw, der = Path(sys.argv[1]), Path(sys.argv[2])
ptax = Ptax.load(raw/"bcb/ptax_usd_2016_2021.json"); mdr = MdrTable(raw/"bcb/mdr_from_2016q1.json")
L = load_ledger(der/"ledger_orders.parquet", ptax)
rec = pd.read_parquet(der/"settlement_records.parquet").merge(pd.read_parquet(der/"truth.parquet")[["record_id","true_ref"]], on="record_id")
tr = rec[(rec.settle_date < "2018-01-01") & rec.true_ref.notna()].copy()
pos = pd.Series(np.arange(len(L.df)), index=L.df.order_ref)
j = pos.loc[tr.true_ref].values
lag = (anchor_date(tr) - L.booked[j]).astype(int)
rho = implied_gross_brl(tr, mdr) / L.expected_brl[j]
print("train records", len(tr))
for m in ["CREDIT","DEBIT","BOLETO"]:
    k = tr.method.values==m
    print(m, "lag q", np.quantile(lag[k],[0,.005,.5,.99,.995,.999,1]).round(1), "rho q", np.quantile(rho[k],[.001,.005,.05,.5,.95,.995,.999]).round(4))
print("share rho in [0.97,1.03]", np.mean((rho>.97)&(rho<1.03)).round(4), "in [0.9,1.2]", np.mean((rho>.9)&(rho<1.2)).round(4))
