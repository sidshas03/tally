import sys

import pandas as pd

D = sys.argv[1]
o = pd.read_csv(f"{D}/olist_orders_dataset.csv", parse_dates=["order_purchase_timestamp","order_approved_at","order_delivered_carrier_date","order_delivered_customer_date"])
it = pd.read_csv(f"{D}/olist_order_items_dataset.csv")
pay = pd.read_csv(f"{D}/olist_order_payments_dataset.csv")
print("orders", o.shape, "items", it.shape, "payments", pay.shape)
print(o.order_status.value_counts().to_dict())
print("payment types", pay.payment_type.value_counts().to_dict())
print("payments per order", pay.groupby("order_id").size().value_counts().sort_index().head(8).to_dict())
print("items per order", it.groupby("order_id").size().value_counts().sort_index().head(8).to_dict())
print("sellers per order", it.groupby("order_id").seller_id.nunique().value_counts().to_dict())
print("installments", pay.payment_installments.value_counts().sort_index().to_dict())
g = it.groupby("order_id").agg(items=("price","sum"), freight=("freight_value","sum"))
g["due"] = g["items"] + g["freight"]
p = pay.groupby("order_id").payment_value.sum().rename("paid")
j = g.join(p, how="inner")
j["diff"] = (j.paid - j.due).round(2)
print("orders with items+payments", len(j))
print("exact match share", (j["diff"].abs() < 0.01).mean().round(4))
print("diff quantiles", j["diff"].quantile([.01,.05,.25,.5,.75,.95,.99]).round(2).to_dict())
cc = pay[pay.payment_type=="credit_card"].groupby("order_id").payment_installments.max()
jj = j.join(cc.rename("inst"), how="inner")
print("credit card: mean diff by installments", jj.groupby(pd.cut(jj.inst,[0,1,3,6,24]), observed=True)["diff"].agg(["mean","median","count"]).round(2).to_dict())
lag = (o.order_approved_at - o.order_purchase_timestamp).dt.total_seconds()/3600
print("approval lag hours", lag.quantile([.5,.9,.99]).round(1).to_dict(), "null approved", o.order_approved_at.isna().sum())
print("date range", o.order_purchase_timestamp.min(), o.order_purchase_timestamp.max())
print("orders per month tail", o.set_index("order_purchase_timestamp").resample("ME").size().tail(6).to_dict())
