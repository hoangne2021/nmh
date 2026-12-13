import os, json

os.environ["OFFLINE"] = "1"
from app.main import app, State, DIR, STATIONS, FIELDS
from app.features import build, fill, COLUMNS
from fastapi.testclient import TestClient
from datetime import datetime
import numpy as np
import pytest

sample = json.loads((DIR / "sample.json").read_text())


def events(n, sid="session"):
    return [
        dict(
            sequence=i,
            session_id=sid,
            source_datetime=d,
            observations=[
                dict(station=s, **dict(zip(FIELDS, row))) for s, row in zip(STATIONS, v)
            ],
        )
        for i, (d, v) in enumerate(sample[:n])
    ]


def test_no_lookahead():
    a = np.asarray([x[1] for x in sample], float)
    t = [datetime.fromisoformat(x[0]) for x in sample]
    x = build(a, t)
    a[25:] = 1e4
    np.testing.assert_equal(x[0], build(a, t)[0])
    assert x[0, 0, COLUMNS.index("lag_24")] == a[0, 0, 0]
    assert x[0, 0, COLUMNS.index("mean_3")] == pytest.approx(a[21:24, 0, 0].mean())


def test_gap_fill():
    a = np.array([1, np.nan, np.nan, np.nan, np.nan, 2.0])
    np.testing.assert_equal(fill(a), [1, 1, 1, 1, np.nan, 2])


def test_session():
    s = State()
    s.ingest(events(24))
    assert not s.forecasts()
    s.ingest(events(25))
    assert s.forecasts()
    assert not s.ingest(events(25))
    s.ingest(events(30)[-1:])
    assert len(s.rows) == 1 and not s.forecasts()
    s.ingest(events(32, "new"))
    assert len(s.rows) == 32 and s.seq == 31
    s.ingest(events(1, "next"))
    assert len(s.rows) == 1 and s.seq == 0 and not s.forecasts()


def test_api_and_training_parity():
    with TestClient(app) as c:
        for p in (
            "/",
            "/docs",
            "/health",
            "/api/v1/model",
            "/api/v1/status",
            "/api/v1/dashboard",
            "/api/v1/observations/latest",
        ):
            assert c.get(p).status_code == 200
        assert c.get("/api/v1/forecasts/latest").json()["count"] == 0
        assert c.get("/api/v1/forecasts/no-such").status_code == 404
        s = app.state.s
        s.ingest(events(120))
        exported = json.loads(
            (DIR.parent / "static/data.js").read_text().split("=", 1)[1][:-1]
        )
        assert s.history[-1]["pred"] == exported["history"][119 - 24]["pred"]
        latest = c.get("/api/v1/forecasts/latest").json()
        assert latest["count"] > 0
        rec = latest["forecasts"][0]
        assert c.get("/api/v1/forecasts/" + rec["station"]).json() == rec
        assert (
            datetime.fromisoformat(rec["forecast_time"])
            - datetime.fromisoformat(rec["observation_time"])
        ).total_seconds() == 3600
        assert len(c.get("/api/v1/observations/latest").json()["observations"]) == 12


def test_missing_current_measurement():
    rows = events(30)
    rows[-1]["observations"][0]["pm25"] = None
    s = State()
    s.ingest(rows)
    assert s.history[-1]["pred"][0] is None
