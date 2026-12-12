import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import RecordingError, create_app, parse_recording


@pytest.fixture(scope="module")
def client(artifacts):
    mp = pytest.MonkeyPatch()
    mp.delenv("ANTHROPIC_API_KEY", raising=False)
    with TestClient(create_app(artifacts)) as c:
        yield c
    mp.undo()


def test_athletes_today_trends(client):
    assert client.get("/health").json()["status"] == "ok"
    keys = [a["key"] for a in client.get("/athletes").json()]
    assert keys == ["maya", "dev", "sam", "priya", "leo"]
    t = client.get("/athletes/priya/today").json()
    assert t["illness"]["flag"]
    tr = client.get("/athletes/maya/trends?days=30").json()
    assert len(tr["dates"]) == len(tr["readiness"]) == len(tr["forecast"]) == 30
    assert client.get("/athletes/nobody/today").status_code == 404


def test_whatif_and_coach(client):
    r = client.post("/athletes/leo/whatif", json={"minutes": 60, "rpe": 6}).json()
    assert r["load"] == 360
    assert r["forecast"]["low"] <= r["forecast"]["mid"] <= r["forecast"]["high"]
    assert client.post("/athletes/leo/whatif", json={"minutes": -1, "rpe": 6}).status_code == 422
    note = client.post("/athletes/sam/coach").json()
    assert "**Plan**" in note["note"]
    assert client.get("/athletes/sam/today").json()["coach"]["note"] == note["note"]


def test_model_report(client):
    m = client.get("/model").json()
    assert {"activity", "recovery"} <= set(m)


def test_recording_upload_round_trip(client):
    csv_text = client.get("/live/circuit.csv").text
    r = client.post("/recognize", files={"file": ("rec.csv", csv_text, "text/csv")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["recording"]["seconds"] > 200
    assert body["segments"]
    assert len(body["signal"]["acc"]) > 100


def test_parse_recording_converts_units():
    t = np.arange(0, 10, 0.01)  # 100 Hz, milliseconds below
    rows = ["timestamp,ax,ay,az,gx,gy,gz"]
    for v in t:
        rows.append(f"{v * 1000:.0f},0,0,9.81,0,0,{np.degrees(0.5):.3f}")
    x, info = parse_recording("\n".join(rows))
    assert abs(len(x) - 500) <= 1
    assert np.allclose(x[:, 2], 1.0, atol=1e-3)
    assert np.allclose(x[:, 5], 0.5, atol=1e-3)
    assert any("m/s" in n for n in info["notes"])
    with pytest.raises(RecordingError):
        parse_recording("t,acc_x\n0,1\n")


def test_live_stream_events(client):
    seen = []
    with client.stream("GET", "/live/stream?workout=run_commute&speed=16") as r:
        event = None
        for line in r.iter_lines():
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:") and event:
                seen.append((event, json.loads(line[5:])))
                if sum(e == "tick" for e, _ in seen) >= 12:
                    break
    assert seen[0][0] == "start"
    ticks = [d for e, d in seen if e == "tick"]
    assert any("current" in d for d in ticks)
    assert all(len(d["acc"]) == 5 for d in ticks)
