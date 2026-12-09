import sys

import pandas as pd

D = sys.argv[1]
t = pd.read_csv(f"{D}/trans.asc", sep=";", low_memory=False)
o = pd.read_csv(f"{D}/order.asc", sep=";")
l = pd.read_csv(f"{D}/loan.asc", sep=";")
print("trans", t.shape, list(t.columns)); print("order", o.shape, list(o.columns)); print("loan", l.shape, list(l.columns))
print(t.operation.value_counts(dropna=False).to_dict())
print(t.k_symbol.value_counts(dropna=False).head(12).to_dict())
print("order k_symbol", o.k_symbol.value_counts().to_dict())
rem = t[t.operation=="PREVOD NA UCET"]
m = rem.merge(o, left_on=["account_id","bank","account"], right_on=["account_id","bank_to","account_to"], how="left", suffixes=("_t","_o"))
print("remittances", len(rem), "with standing order key", m.order_id.notna().sum())
mm = m[m.order_id.notna()]
print("amount equal share", (abs(mm.amount_t-mm.amount_o)<0.01).mean().round(3), "rel diff q", ((mm.amount_t-mm.amount_o)/mm.amount_o).quantile([.05,.5,.95]).round(3).to_dict())
print("orders per account", o.groupby("account_id").size().value_counts().sort_index().to_dict())
print("date range", t.date.min(), t.date.max())
