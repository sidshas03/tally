import sys
import time
from pathlib import Path

from tally.derive import derive, save
from tally.reference import MdrTable, Ptax

raw = Path(sys.argv[1]); out = Path(sys.argv[2])
t = time.time()
d = derive(raw, Ptax.load(raw / "bcb/ptax_usd_2016_2021.json"), MdrTable(raw / "bcb/mdr_from_2016q1.json"))
save(d, out)
print(f"built in {time.time()-t:.1f}s")
for name in ["ledger_lines", "ledger_orders", "records", "payouts", "truth"]:
    print(name, getattr(d, name).shape)
print(d.records.head(3).to_string()); print(d.ledger_orders.head(2).T.to_string())
print("orphans", d.truth.true_ref.isna().sum(), "methods", d.records.method.value_counts().to_dict())
print("payouts: records per payout", d.payouts.n_records.describe().round(1).to_dict())
