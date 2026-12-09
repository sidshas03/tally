import sys

import pandas as pd

D=sys.argv[1]
it=pd.read_csv(f"{D}/olist_order_items_dataset.csv"); pay=pd.read_csv(f"{D}/olist_order_payments_dataset.csv")
g=it.groupby("order_id").apply(lambda x:(x.price+x.freight_value).sum(), include_groups=False).rename("due")
p=pay.groupby("order_id").agg(paid=("payment_value","sum"), types=("payment_type",lambda s:"+".join(sorted(set(s)))), inst=("payment_installments","max"))
j=p.join(g,how="inner"); j["diff"]=(j.paid-j.due).round(2); d=j[j["diff"].abs()>=0.01]
print(len(d), d.types.value_counts().head(5).to_dict()); print((d["diff"]/d.due).describe().round(3).to_dict())
print("orders w/ payments but no items", len(set(pay.order_id)-set(it.order_id)))
