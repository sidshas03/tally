"""Service test against the real derived data and trained models (skipped if absent)."""
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "reports/models.pkl"
pytestmark = pytest.mark.skipif(not MODELS.exists(), reason="run `tally eval` first")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    from fastapi.testclient import TestClient

    from tally.service import Engine, create_app
    eng = Engine(ROOT / "data/raw", ROOT / "data/derived", MODELS, tmp_path_factory.mktemp("j") / "j.db")
    return TestClient(create_app(eng))


def _records(n=40):
    r = pd.read_parquet(ROOT / "data/derived/settlement_records.parquet")
    r = r[r.settle_date >= "2018-07-01"].head(n).copy()
    r["settle_date"] = r.settle_date.dt.strftime("%Y-%m-%d")
    return r.to_dict("records")


def test_reconcile_routes_and_balances(client):
    res = client.post("/v1/reconcile", json={"records": _records()})
    assert res.status_code == 200
    ds = res.json()["decisions"]
    assert {d["bucket"] for d in ds} <= {"auto_match", "human_review", "reject"}
    for d in ds:
        ec = d["expected_cost_usd"]
        assert ec[d["bucket"]] == min(ec.values())  # chosen bucket is the cheapest
        if "journal_entry" in d:
            je = d["journal_entry"]
            assert sum(x["debit"] for x in je) == sum(x["credit"] for x in je)


def test_idempotent_replay(client):
    recs = _records(5)
    first = client.post("/v1/reconcile", json={"records": recs}).json()["decisions"]
    again = client.post("/v1/reconcile", json={"records": recs}).json()["decisions"]
    assert all(a.get("replayed") for a in again)
    assert [a["bucket"] for a in again] == [f["bucket"] for f in first]


def test_rejects_bad_input(client):
    bad = _records(1)
    bad[0]["method"] = "PIX"
    assert client.post("/v1/reconcile", json={"records": bad}).status_code == 422


def test_resolution_takes_the_slot_once(client):
    body = {"order_ref": "SO-TEST000001", "method": "CREDIT", "inst_no": 2}
    assert client.post("/v1/resolutions/ST-X1", json=body).status_code == 200
    assert client.post("/v1/resolutions/ST-X2", json=body).status_code == 409


def test_policy_explains_the_rule(client):
    pol = client.get("/v1/policy").json()
    assert pol["rules"]["expected_cost"]["reject"] == "q * C_miss"
    assert 0 < pol["t_reject"] < 1


def test_a_record_is_resolved_once(client):
    body = {"order_ref": None, "method": "DEBIT", "inst_no": 1, "note": "no order for this"}
    assert client.post("/v1/resolutions/ST-X3", json=body).status_code == 200
    again = client.post("/v1/resolutions/ST-X3", json=body | {"order_ref": "SO-TEST000002"})
    assert again.status_code == 409
    assert "already resolved" in again.json()["detail"]


def test_candidates_are_ranked_and_include_the_proposal(client):
    rec = _records(3)[0]
    cands = client.post("/v1/candidates?k=5", json=rec).json()["candidates"]
    assert 0 < len(cands) <= 5
    scores = [c["pair_score"] for c in cands]
    assert scores == sorted(scores, reverse=True)
    top = client.post("/v1/reconcile", json={"records": [rec]}).json()["decisions"][0]
    if top["match"]:
        assert cands[0]["order_ref"] == top["match"]["order_ref"]


def test_journal_lists_model_and_human_entries(client):
    client.post("/v1/reconcile", json={"records": _records(2)})
    j = client.get("/v1/journal?limit=500").json()
    seqs = [e["seq"] for e in j["entries"]]
    assert seqs == sorted(seqs, reverse=True)
    assert j["totals"]["human"] >= 1 and j["totals"]["model"] >= 2
    assert all(e["model_fp"] == "human" for e in client.get("/v1/journal?kind=human").json()["entries"])
