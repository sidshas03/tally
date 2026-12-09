"""Demo-only routes: browse test-period payouts, reconcile one, and compare
with ground truth. Nothing here is part of the matching path; truth is read
only to colour the UI and is labelled as such."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from . import calibration as cal
from .service import Engine, RecordIn, Resolution

TEST_START = "2018-07-01"
STATIC = Path(__file__).parent / "static"


def mount_demo(app: FastAPI, engine: Engine, der: Path, reports: Path = Path("reports")) -> None:
    rec = pd.read_parquet(der / "settlement_records.parquet")
    rec = rec[rec.settle_date >= TEST_START].copy()
    truth = pd.read_parquet(der / "truth.parquet").set_index("record_id")
    rec["true_ref"] = truth.true_ref.reindex(rec.record_id).values
    rec["settle_date"] = rec.settle_date.dt.strftime("%Y-%m-%d")
    by_payout = dict(tuple(rec.groupby("payout_id")))
    by_record = rec.set_index("record_id")
    pays = (rec.groupby("payout_id")
               .agg(settle_date=("settle_date", "first"), n=("record_id", "size"),
                    amount_brl_cents=("net_brl_cents", "sum"),
                    orphans=("true_ref", lambda s: int(s.isna().sum())))
               .reset_index())
    # payouts in the order the harness replayed them, so we can rebuild the slot
    # state each one arrived to
    seq = {pid: i for i, pid in enumerate(rec.sort_values(["settle_date", "payout_id"]).payout_id.unique())}
    consumed = pd.read_parquet(reports / "test_consumed_slots.parquet")
    pays = pays[(pays.n >= 5) & (pays.n <= 400)].sort_values("settle_date")
    orders = engine.L.df.set_index("order_ref")

    # equal-mass bins above 0.9, where nearly all records and every routing
    # decision sit; equal-width bins leave that region as one dot
    z = np.load(reports / "test_scores.npz", allow_pickle=True)
    zoom = {}
    for name, key in (("stage2_raw", "p_raw"), ("final", "p")):
        m = z[key] > 0.9
        zoom[name] = [{"conf": b.conf, "acc": b.acc, "n": b.n} for b in cal.bins(z[key][m], z["y"][m], 12, "quantile")]

    @app.get("/")
    def case_study():
        return FileResponse(STATIC / "site.html")

    @app.get("/console")
    def console():
        return FileResponse(STATIC / "index.html")

    all_rec = pd.read_parquet(der / "settlement_records.parquet", columns=["record_id", "payout_id"])
    summary = {
        "ledger_orders": int(len(engine.L.df)),
        "settlement_records": int(len(all_rec)),
        "payouts": int(all_rec.payout_id.nunique()),
        "orphans": int(truth.true_ref.isna().sum()),
        "test_payouts": int(rec.payout_id.nunique()),
    }

    @app.get("/demo/summary")
    def dataset_summary():
        return summary

    @app.get("/demo/sample-record")
    def sample_record(seed: int = 0):
        """One real test-period settlement record, shaped as a /v1/reconcile request
        body, so the case study page can call the actual API."""
        x = rec.sample(1, random_state=seed % 100_000).iloc[0]
        return {k: (int(x[k]) if k in ("inst_no", "inst_total", "net_brl_cents") else str(x[k]))
                for k in RecordIn.model_fields}

    @app.get("/demo/payouts")
    def payouts():
        return pays.to_dict("records")

    def taken_before(payout_id: str) -> set:
        before = consumed[consumed.payout_seq < seq[payout_id]]
        return set(zip(before.order_ref, before.method, before.inst_no.astype(int), strict=True))

    @app.get("/demo/records/{record_id}/candidates")
    def record_candidates(record_id: str, k: int = 5):
        """Candidates as of the payout's arrival: slots settled by earlier payouts in
        the replay, plus anything an analyst has resolved since."""
        if record_id not in by_record.index:
            raise HTTPException(404, "unknown record")
        x = by_record.loc[record_id]
        r = RecordIn(record_id=record_id, **{c: (int(x[c]) if c in ("inst_no", "inst_total", "net_brl_cents") else str(x[c]))
                                             for c in RecordIn.model_fields if c != "record_id"})
        taken = taken_before(x.payout_id) | engine.taken_slots()
        return {"record_id": record_id, "candidates": engine.candidates(r, k=min(max(k, 1), 10), taken=taken),
                "true_ref": x.true_ref if isinstance(x.true_ref, str) else None}

    @app.post("/demo/records/{record_id}/resolve")
    def record_resolve(record_id: str, r: Resolution):
        """/v1/resolutions, plus the replay's slot state. Slots settled by earlier
        payouts in the replay are not in the service's slot table (the demo never
        writes them there), so they are checked here."""
        if record_id not in by_record.index:
            raise HTTPException(404, "unknown record")
        x = by_record.loc[record_id]
        if r.order_ref and (r.order_ref, r.method, r.inst_no) in taken_before(x.payout_id):
            raise HTTPException(409, "slot already settled by an earlier payout")
        return engine.resolve(record_id, r)

    @app.post("/demo/payouts/{payout_id}/reconcile")
    def reconcile_payout(payout_id: str):
        if payout_id not in by_payout:
            raise HTTPException(404, "unknown payout")
        r = by_payout[payout_id]
        cols = list(RecordIn.model_fields)
        taken = taken_before(payout_id)
        decisions = engine.decide([RecordIn(**x) for x in r[cols].to_dict("records")], taken=taken)
        resolved = engine.resolutions(list(r.record_id))
        rows = []
        for x, dcs in zip(r.to_dict("records"), decisions, strict=True):
            m = dcs.get("match")
            o = orders.loc[m["order_ref"]] if m else None
            rows.append({
                "record": {k: x[k] for k in cols},
                "decision": dcs,
                "ledger": None if o is None else {
                    "order_ref": m["order_ref"], "booked_date": str(o.booked_date)[:10],
                    "customer_city": o.customer_city, "expected_usd": o.expected_usd_cents / 100,
                    "n_items": int(o.n_items), "methods": o.methods, "max_inst": int(o.max_inst)},
                "truth": {"true_ref": x["true_ref"] if isinstance(x["true_ref"], str) else None,
                          "correct": (m is not None and m["order_ref"] == x["true_ref"])},
                "resolution": resolved.get(x["record_id"]),
            })
        return {"payout_id": payout_id, "amount_brl_cents": int(r.net_brl_cents.sum()),
                "slots_taken_before": len(taken), "rows": rows}

    @app.get("/demo/report")
    def report():
        out = json.loads((reports / "report.json").read_text())
        for name, key in (("berka_sanity.json", "berka_sanity"), ("tail_calibration.json", "tail_calibration")):
            f = reports / name
            if f.exists():
                out[key] = json.loads(f.read_text())
        # months with no auto-matches have O/E = NaN, which is not valid JSON; the page uses by_inst only
        out.get("tail_calibration", {}).pop("by_month", None)
        out["reliability_zoom"] = zoom
        return out
