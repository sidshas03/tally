import sys
from pathlib import Path

import pandas as pd

import tally.candidates as C
from tally.matcher_ctx import load_ledger
from tally.reference import MdrTable, Ptax

raw, der = Path(sys.argv[1]), Path(sys.argv[2])
ptax = Ptax.load(raw/"bcb/ptax_usd_2016_2021.json"); mdr = MdrTable(raw/"bcb/mdr_from_2016q1.json")
L = load_ledger(der/"ledger_orders.parquet", ptax)
rec = pd.read_parquet(der/"settlement_records.parquet").merge(pd.read_parquet(der/"truth.parquet")[["record_id","true_ref"]], on="record_id")
s = rec.sample(5000, random_state=1).reset_index(drop=True); has = s.true_ref.notna().values
for k in [40]:
    C.TOP_K = k
    c = C.generate(s, L, mdr)
    c["t"] = L.df.order_ref.to_numpy()[c.led_i] == s.true_ref.to_numpy()[c.rec_i]
    hit = c.groupby("rec_i").t.any().reindex(range(len(s)), fill_value=False).values
    tr = c[c.t]
    print(k, "completeness", hit[has].mean().round(4), "mean cands", round(len(c)/len(s),1),
          "true amount_rank median/p95", tr.amount_rank.median(), tr.amount_rank.quantile(.95))
    if k == 10**6:
        miss = s[has & ~hit]; print("misses by method", miss.method.value_counts().to_dict(), "inst", miss.inst_total.value_counts().head(5).to_dict())
        ct = c[c.t]; print("true city_prefix rate", ct.city_prefix.mean().round(3), "inst_match", ct.inst_match.mean().round(3))
