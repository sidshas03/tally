"""HTTP service: score settlement records against the ledger and route them.

Every decision is written to an append-only SQLite journal with a hash of the
input record, the model fingerprint and the cost model, so a decision can be
traced back to exactly what produced it. Re-sending a record that is already
decided returns the stored decision (idempotent on record_id + input hash).
"""
from __future__ import annotations

import hashlib
import json
import pickle
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from .allocate import journal_entry
from .candidates import PAIR_FEATURES, generate
from .matcher_ctx import FUNCTION, load_ledger
from .model import decision_frame, decision_scores, exists_scores
from .reference import MdrTable, Ptax, quarter_key
from .routing import AUTO, CostModel, analytic_thresholds, expected_costs, route_analytic

SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  record_id TEXT NOT NULL,
  input_hash TEXT NOT NULL,
  model_fp TEXT NOT NULL,
  decided_at REAL NOT NULL,
  body TEXT NOT NULL,
  UNIQUE(record_id, input_hash, model_fp)
);
CREATE TABLE IF NOT EXISTS consumed_slots (
  order_ref TEXT NOT NULL, method TEXT NOT NULL, inst_no INTEGER NOT NULL,
  record_id TEXT NOT NULL,
  PRIMARY KEY (order_ref, method, inst_no)
);
"""


class RecordIn(BaseModel):
    record_id: str
    payout_id: str
    settle_date: str = Field(description="YYYY-MM-DD")
    method: str = Field(pattern="^(CREDIT|DEBIT|BOLETO)$")
    inst_no: int = Field(ge=1)
    inst_total: int = Field(ge=1)
    net_brl_cents: int = Field(gt=0)
    descriptor: str = Field(max_length=22)


class Resolution(BaseModel):
    order_ref: str | None = Field(description="the order the analyst confirmed, or null for no match")
    method: str = Field(pattern="^(CREDIT|DEBIT|BOLETO)$")
    inst_no: int = Field(ge=1)
    analyst: str = Field(default="analyst", max_length=64)
    note: str = Field(default="", max_length=500)
    model_bucket: str | None = Field(default=None, description="the bucket the model chose, kept for the audit trail")
    model_order_ref: str | None = None


class Batch(BaseModel):
    records: list[RecordIn] = Field(min_length=1, max_length=5000)


class Engine:
    def __init__(self, raw: Path, der: Path, models: Path, journal: Path):
        self.ptax = Ptax.load(raw / "bcb/ptax_usd_2016_2021.json")
        self.mdr = MdrTable(raw / "bcb/mdr_from_2016q1.json")
        self.L = load_ledger(der / "ledger_orders.parquet", self.ptax)
        self.lines = pd.read_parquet(der / "ledger_lines.parquet")
        blob = models.read_bytes()
        self.model_fp = hashlib.sha256(blob).hexdigest()[:16]
        m = pickle.loads(blob)
        self.m1, self.m2, self.cal, self.post = m["stage1"], m["stage2"], m["calibrator"], m["post_calibrator"]
        self.exists, self.exists_cal = m["exists_model"], m["exists_calibrator"]
        self.cm = CostModel(**m["cost_model"])
        self.db = sqlite3.connect(journal, check_same_thread=False)
        self.db.executescript(SCHEMA)
        self.lock = threading.Lock()
        self.counters = {"decisions_total": 0, "auto_match_total": 0, "human_review_total": 0,
                         "reject_total": 0, "replayed_total": 0, "resolved_total": 0,
                         "batch_seconds_sum": 0.0, "batches_total": 0}

    def decide(self, records: list[RecordIn], taken: set | None = None) -> list[dict]:
        """Score, route and journal a batch. `taken` overrides the slot state
        (used by the demo to replay a payout as of its arrival); when it is
        given, nothing is written to the slot table."""
        t0 = time.perf_counter()
        rec = pd.DataFrame([r.model_dump() for r in records])
        rec["settle_date"] = pd.to_datetime(rec.settle_date)
        hashes = [hashlib.sha256(json.dumps(r.model_dump(), sort_keys=True).encode()).hexdigest()[:16]
                  for r in records]
        pairs = generate(rec, self.L, self.mdr)
        if len(pairs):
            s1 = self.m1.predict_proba(pairs[PAIR_FEATURES].to_numpy(np.float32))[:, 1]
        else:
            s1 = np.array([])
        d = decision_frame(pairs, s1, len(rec)) if len(pairs) else pd.DataFrame(
            {"rec_i": range(len(rec)), "led_i": -1, "has_candidate": False, "s1_top": 0.0})
        p_pre = self.cal.transform(decision_scores(self.m2, d)) if len(pairs) else np.zeros(len(rec))
        lost = self._lost(d, p_pre, rec, taken)
        p = self.post.transform(p_pre, lost) if len(pairs) else p_pre
        p = np.where(d.has_candidate.to_numpy(), p, 0.0)
        q = np.maximum(self.exists_cal.transform(exists_scores(self.exists, d)), p) if len(pairs) else np.zeros(len(rec))
        rate = self.ptax.rate_on_or_before(rec.settle_date.values.astype("datetime64[D]"))
        amt = rec.net_brl_cents.to_numpy() / 100.0 / rate
        bucket = route_analytic(p, q, amt, self.cm)
        ec = expected_costs(p, q, amt, self.cm)
        th = analytic_thresholds(self.cm, amt)
        out = []
        for i, r in enumerate(records):
            li = int(d.led_i.iat[i])
            order = self.L.df.iloc[li] if li >= 0 else None
            body = {
                "record_id": r.record_id, "bucket": str(bucket[i]), "confidence": round(float(p[i]), 6),
                "match_exists": round(float(q[i]), 6),
                "amount_usd": round(float(amt[i]), 2),
                "match": None if order is None else {"order_ref": order.order_ref,
                                                     "booked_date": str(order.booked_date)[:10]},
                "reason": "no_candidate" if order is None else ("slot_contested" if lost[i] else "scored"),
                "expected_cost_usd": {"auto_match": round(float(ec[0, i]), 4),
                                      "human_review": round(float(ec[1, i]), 4),
                                      "reject": round(float(ec[2, i]), 4)},
                "thresholds": {"t_auto": round(float(th["t_auto"][i]), 6),
                               "t_reject": round(float(th["t_reject"][i]), 6)},
                "model_fp": self.model_fp,
            }
            if order is not None:
                body["slot"] = [order.order_ref, r.method, r.inst_no]
            if order is not None and bucket[i] == AUTO:
                quarter = quarter_key(pd.Timestamp(r.settle_date) - pd.Timedelta(days=30 * r.inst_no))
                f = self.mdr.rate(quarter, FUNCTION[r.method], r.inst_total) / 100 if r.method in FUNCTION else 0.0
                items = self.lines[self.lines.order_ref == order.order_ref]
                body["journal_entry"] = journal_entry(r.model_dump(), order.to_dict(), items, f, float(rate[i]))
            out.append(self._journal(r.record_id, hashes[i], body, consume=taken is None))
        self.counters["batches_total"] += 1
        self.counters["batch_seconds_sum"] += time.perf_counter() - t0
        return out

    def candidates(self, r: RecordIn, k: int = 5, taken: set | None = None) -> list[dict]:
        """The top-k ledger orders for one record by stage-1 pair score, with the
        features an analyst would check. Read-only: nothing is journaled."""
        rec = pd.DataFrame([r.model_dump()])
        rec["settle_date"] = pd.to_datetime(rec.settle_date)
        pairs = generate(rec, self.L, self.mdr)
        if not len(pairs):
            return []
        s1 = self.m1.predict_proba(pairs[PAIR_FEATURES].to_numpy(np.float32))[:, 1]
        pairs = pairs.assign(s1=s1).sort_values("s1", ascending=False)
        total = float(pairs.s1.sum()) or 1.0
        if taken is None:
            taken = self.taken_slots()
        out = []
        for rank, x in enumerate(pairs.head(k).itertuples(), 1):
            o = self.L.df.iloc[int(x.led_i)]
            out.append({
                "rank": rank, "order_ref": o.order_ref, "booked_date": str(o.booked_date)[:10],
                "customer_city": o.customer_city, "expected_usd": round(o.expected_usd_cents / 100, 2),
                "max_inst": int(o.max_inst), "pair_score": round(float(x.s1), 6),
                "share": round(float(x.s1) / total, 4), "amount_ratio": round(float(np.exp(x.log_rho)), 4),
                "lag_days": int(x.lag_days), "inst_match": bool(x.inst_match), "city_sim": round(float(x.city_sim), 3),
                "slot_taken": (o.order_ref, r.method, r.inst_no) in taken,
            })
        return out

    def taken_slots(self) -> set:
        with self.lock:
            return {tuple(r) for r in self.db.execute("SELECT order_ref, method, inst_no FROM consumed_slots")}

    def resolve(self, record_id: str, r: Resolution) -> dict:
        """Journal an analyst's answer and take the slot. One resolution per record:
        the journal is append-only, so a correction is a new record of its own."""
        body = {"record_id": record_id, "bucket": "resolved", "decision": "match" if r.order_ref else "no_match",
                "match": r.order_ref and {"order_ref": r.order_ref}, "slot": r.order_ref and [r.order_ref, r.method, r.inst_no],
                "analyst": r.analyst, "note": r.note, "model_bucket": r.model_bucket,
                "model_order_ref": r.model_order_ref, "model_fp": "human"}
        with self.lock:
            if self.db.execute("SELECT 1 FROM decisions WHERE record_id=? AND model_fp='human'", (record_id,)).fetchone():
                raise HTTPException(409, "record already resolved")
            if r.order_ref:
                try:
                    self.db.execute("INSERT INTO consumed_slots VALUES (?,?,?,?)",
                                    (r.order_ref, r.method, r.inst_no, record_id))
                except sqlite3.IntegrityError:
                    who = self.db.execute("SELECT record_id FROM consumed_slots WHERE order_ref=? AND method=? AND inst_no=?",
                                          (r.order_ref, r.method, r.inst_no)).fetchone()
                    raise HTTPException(409, f"slot already taken by {who[0]}") from None
            now = time.time()
            body["decided_at"] = now
            self.db.execute("INSERT INTO decisions(record_id,input_hash,model_fp,decided_at,body) VALUES (?,?,?,?,?)",
                            (record_id, "human", "human", now, json.dumps(body)))
            self.db.commit()
            self.counters["resolved_total"] += 1
        return body

    def resolutions(self, record_ids: list[str]) -> dict[str, dict]:
        if not record_ids:
            return {}
        with self.lock:
            marks = ",".join("?" * len(record_ids))
            rows = self.db.execute(
                f"SELECT record_id, body FROM decisions WHERE model_fp='human' AND record_id IN ({marks})",
                record_ids).fetchall()
        return {rid: json.loads(b) for rid, b in rows}

    def journal(self, limit: int = 100, before: int | None = None, record_id: str | None = None,
                kind: str | None = None) -> dict:
        where, args = [], []
        if before is not None:
            where.append("seq < ?"); args.append(before)
        if record_id:
            where.append("record_id = ?"); args.append(record_id)
        if kind == "human":
            where.append("model_fp = 'human'")
        elif kind == "model":
            where.append("model_fp != 'human'")
        sql = "SELECT seq, record_id, input_hash, model_fp, decided_at, body FROM decisions"
        if where:
            sql += " WHERE " + " AND ".join(where)
        with self.lock:
            rows = self.db.execute(sql + " ORDER BY seq DESC LIMIT ?", (*args, limit)).fetchall()
            totals = dict(self.db.execute(
                "SELECT CASE WHEN model_fp='human' THEN 'human' ELSE 'model' END, COUNT(*) FROM decisions GROUP BY 1").fetchall())
            slots = self.db.execute("SELECT COUNT(*) FROM consumed_slots").fetchone()[0]
        return {"entries": [{"seq": q, "record_id": rid, "input_hash": h, "model_fp": fp, "decided_at": t,
                             "body": json.loads(b)} for q, rid, h, fp, t, b in rows],
                "totals": {"model": totals.get("model", 0), "human": totals.get("human", 0), "slots_taken": slots}}

    def _lost(self, d: pd.DataFrame, p: np.ndarray, rec: pd.DataFrame, taken: set | None) -> np.ndarray:
        """Greedy one-to-one rule, the same as the harness replay: highest p
        first, and a slot already taken by an earlier decision is lost."""
        if taken is None:
            with self.lock:
                taken = {tuple(r) for r in self.db.execute("SELECT order_ref, method, inst_no FROM consumed_slots")}
        seen = set(taken)
        refs = self.L.df.order_ref.to_numpy()
        lost = np.zeros(len(d), bool)
        for i in np.argsort(-p, kind="stable"):
            li = int(d.led_i.iat[i])
            if li < 0:
                continue
            slot = (refs[li], rec.method.iat[i], int(rec.inst_no.iat[i]))
            if slot in seen:
                lost[i] = True
            else:
                seen.add(slot)
        return lost

    def _journal(self, record_id: str, h: str, body: dict, consume: bool = True) -> dict:
        with self.lock:
            row = self.db.execute("SELECT body FROM decisions WHERE record_id=? AND input_hash=? AND model_fp=?",
                                  (record_id, h, self.model_fp)).fetchone()
            if row:
                self.counters["replayed_total"] += 1
                return json.loads(row[0]) | {"replayed": True}
            self.db.execute("INSERT INTO decisions(record_id,input_hash,model_fp,decided_at,body) VALUES (?,?,?,?,?)",
                            (record_id, h, self.model_fp, time.time(), json.dumps(body, default=str)))
            if consume and body["bucket"] == AUTO and body.get("slot"):
                self.db.execute("INSERT OR IGNORE INTO consumed_slots VALUES (?,?,?,?)", (*body["slot"], record_id))
            self.db.commit()
            self.counters["decisions_total"] += 1
            self.counters[f"{body['bucket']}_total"] += 1
        return body


def create_app(engine: Engine, demo_dir: Path | None = None) -> FastAPI:
    app = FastAPI(title="Tally", version="0.1.0")
    if demo_dir is not None:
        from .demo import mount_demo
        mount_demo(app, engine, demo_dir)

    @app.get("/health")
    def health():
        return {"ok": True, "model_fp": engine.model_fp, "ledger_orders": len(engine.L.df)}

    @app.get("/v1/policy")
    def policy():
        cm = engine.cm
        return {"cost_model": cm.as_dict(),
                "rules": {"expected_cost": {"auto_match": "(1 - p) * C_wrong(a)", "human_review": "C_review",
                                            "reject": "q * C_miss"},
                          "C_wrong(a)": "c0 + lam * a", "route": "argmin of expected cost",
                          "p": "P(proposed order is right)", "q": "P(record has any ledger match)"},
                "t_reject": cm.c_review / cm.c_miss,
                "t_auto_examples": {str(a): float(1 - cm.c_review / cm.c_wrong(a)) for a in (10, 50, 200, 1000)}}

    @app.post("/v1/reconcile")
    def reconcile(batch: Batch):
        try:
            return {"decisions": engine.decide(batch.records)}
        except ValueError as e:  # e.g. a settle_date outside PTAX coverage
            raise HTTPException(422, str(e)) from e

    @app.post("/v1/candidates")
    def candidates(r: RecordIn, k: int = 5):
        """Top-k orders for one record, for the analyst working a review."""
        try:
            return {"record_id": r.record_id, "candidates": engine.candidates(r, k=min(max(k, 1), 20))}
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

    @app.post("/v1/resolutions/{record_id}")
    def resolve(record_id: str, r: Resolution):
        """An analyst's answer for a reviewed record. Takes the slot so later
        batches see it, and is journaled like any other decision."""
        return engine.resolve(record_id, r)

    @app.get("/v1/journal")
    def journal(limit: int = 100, before: int | None = None, record_id: str | None = None, kind: str | None = None):
        """The append-only decision log, newest first. kind = model | human."""
        return engine.journal(min(max(limit, 1), 500), before, record_id, kind)

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics():
        return "".join(f"tally_{k} {v}\n" for k, v in engine.counters.items())

    return app
