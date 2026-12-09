"""Demo routes against the real replay state (skipped if the eval has not run).

The point of these: the demo replays test payouts with the slots that earlier
payouts settled, and those slots live in the harness output, not in the
service's slot table. The demo's resolve route has to refuse them anyway, or an
analyst could book an instalment twice.
"""
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
pytestmark = pytest.mark.skipif(not (REPORTS / "test_consumed_slots.parquet").exists(), reason="run `tally eval` first")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    from fastapi.testclient import TestClient

    from tally.demo import mount_demo
    from tally.service import Engine, create_app
    eng = Engine(ROOT / "data/raw", ROOT / "data/derived", REPORTS / "models.pkl", tmp_path_factory.mktemp("j") / "j.db")
    app = create_app(eng)
    mount_demo(app, eng, ROOT / "data/derived", REPORTS)
    return TestClient(app)


@pytest.fixture(scope="module")
def late_records():
    """Records from the last test payouts, which arrive after almost every slot was settled."""
    r = pd.read_parquet(ROOT / "data/derived/settlement_records.parquet", columns=["record_id", "settle_date", "payout_id"])
    r = r[r.settle_date >= "2018-07-01"].sort_values(["settle_date", "payout_id"])
    return list(r.record_id.iloc[-50:])


def _settled_early():
    c = pd.read_parquet(REPORTS / "test_consumed_slots.parquet")
    s = c[c.payout_seq == 0].iloc[0]
    return {"order_ref": s.order_ref, "method": s.method, "inst_no": int(s.inst_no)}


def test_slot_settled_earlier_in_the_replay_is_refused(client, late_records):
    res = client.post(f"/demo/records/{late_records[0]}/resolve", json=_settled_early())
    assert res.status_code == 409
    assert "earlier payout" in res.json()["detail"]
    # refused means nothing was written
    assert client.get(f"/v1/journal?record_id={late_records[0]}&kind=human").json()["entries"] == []


def test_free_slot_resolves_once_and_is_then_taken(client, late_records):
    a, b = late_records[1], late_records[2]
    slot = {"order_ref": "SO-DEMOTEST01", "method": "CREDIT", "inst_no": 1}
    ok = client.post(f"/demo/records/{a}/resolve", json=slot | {"note": "checked by hand"})
    assert ok.status_code == 200
    assert ok.json()["decision"] == "match" and ok.json()["note"] == "checked by hand"

    # the same record cannot be answered twice
    assert client.post(f"/demo/records/{a}/resolve", json={**slot, "order_ref": None}).status_code == 409
    # and another record cannot claim the slot it took
    taken = client.post(f"/demo/records/{b}/resolve", json=slot)
    assert taken.status_code == 409 and a in taken.json()["detail"]

    entries = client.get(f"/v1/journal?record_id={a}&kind=human").json()["entries"]
    assert len(entries) == 1 and entries[0]["body"]["match"]["order_ref"] == "SO-DEMOTEST01"


def test_candidates_reflect_replay_state(client, late_records):
    body = client.get(f"/demo/records/{late_records[3]}/candidates?k=5").json()
    assert body["record_id"] == late_records[3]
    assert all({"order_ref", "pair_score", "slot_taken"} <= c.keys() for c in body["candidates"])


def test_unknown_record_is_404(client):
    assert client.post("/demo/records/ST-NOPE/resolve", json=_settled_early()).status_code == 404
    assert client.get("/demo/records/ST-NOPE/candidates").status_code == 404
