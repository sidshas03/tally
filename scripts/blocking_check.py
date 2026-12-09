import sys
import time
from pathlib import Path

import pandas as pd

from tally.candidates import generate
from tally.matcher_ctx import load_ledger
from tally.reference import MdrTable, Ptax

raw, der = Path(sys.argv[1]), Path(sys.argv[2])
ptax = Ptax.load(raw/"bcb/ptax_usd_2016_2021.json"); mdr = MdrTable(raw/"bcb/mdr_from_2016q1.json")
L = load_ledger(der/"ledger_orders.parquet", ptax)
rec = pd.read_parquet(der/"settlement_records.parquet").merge(pd.read_parquet(der/"truth.parquet")[["record_id","true_ref"]], on="record_id")
s = rec.sample(20000, random_state=0).reset_index(drop=True)
t=time.time(); c = generate(s, L, mdr); print(f"{time.time()-t:.1f}s pairs {len(c)}")
c["is_true"] = (L.df.order_ref.to_numpy()[c.led_i] == s.true_ref.to_numpy()[c.rec_i])
has = s.true_ref.notna()
rec_hit = c.groupby("rec_i").is_true.any().reindex(range(len(s)), fill_value=False)
print("pair completeness (true pair kept):", rec_hit[has.values].mean().round(4))
print("records with no candidates:", (~pd.Series(range(len(s))).isin(c.rec_i)).mean().round(4))
print("cands/record", c.groupby("rec_i").size().describe().round(1).to_dict())
print("reduction ratio vs full cross product:", 1 - len(c)/(len(s)*len(L.df)))
