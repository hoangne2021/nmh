"""One async consumer per process. Use one Uvicorn worker on Render."""

import os

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
import asyncio, json, logging, time, hashlib, math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from contextlib import asynccontextmanager, suppress
from collections import deque
import httpx, joblib, websockets, numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from .features import STATIONS, FIELDS, COLUMNS, build, predict_all

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "artifacts"
URL = os.getenv(
    "OBSERVATION_HTTP_URL", "https://beijing-observation-simulator.onrender.com"
).rstrip("/")
WS = os.getenv(
    "OBSERVATION_WS_URL", URL.replace("https://", "wss://").replace("http://", "ws://")
).rstrip("/")
LIVE = URL + "/api/v1/live"
log = logging.getLogger("uvicorn.error")


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def number(x):
    return round(float(x), 4) if x is not None and math.isfinite(float(x)) else None


class State:
    def __init__(self):
        self.meta = json.loads((DIR / "metrics.json").read_text())
        path = DIR / "model.joblib"
        if hashlib.sha256(path.read_bytes()).hexdigest() != self.meta["model_sha256"]:
            raise ValueError("Model checksum mismatch")
        self.model = joblib.load(path)
        if self.model["columns"] != COLUMNS or COLUMNS != json.loads(
            (DIR / "feature_columns.json").read_text()
        ):
            raise ValueError("Feature contract mismatch")
        self.session = None
        self.seq = -1
        self.updated = 0
        self.mode = "connecting"
        self.rows = deque(maxlen=76)
        self.history = []
        self.last_forecast = None
        self.cycle = None

    def ingest(self, events):
        changed = False
        for e in events:
            if not isinstance(e, dict) or "observations" not in e:
                continue
            sid = str(e["session_id"])
            seq = int(e["sequence"])
            t = datetime.fromisoformat(e["source_datetime"])
            if self.session == sid and seq <= self.seq:
                continue
            obs = {o["station"]: o for o in e["observations"]}
            a = [[number(obs.get(s, {}).get(k)) for k in FIELDS] for s in STATIONS]
            if (
                self.session != sid
                or self.cycle != e.get("cycle")
                or (
                    self.rows
                    and (
                        t - self.rows[-1][0] != timedelta(hours=1)
                        or seq != self.seq + 1
                    )
                )
            ):
                self.rows.clear()
                self.last_forecast = None
            self.session, self.seq, self.cycle = sid, seq, e.get("cycle")
            self.rows.append((t, a))
            changed = True
        if not changed:
            return False
        self.updated = time.monotonic()
        dates, inputs = zip(*self.rows)
        raw = np.asarray(inputs, dtype=float)
        pred = np.full(raw.shape[:2], np.nan)
        if len(raw) >= 25:
            X = build(raw, dates)
            ok = np.isfinite(X).all(2) & np.isfinite(raw[24:, :, 0])
            if ok.any():
                pred[24:][ok] = predict_all(self.model, X[ok])[:, self.model["index"]]
        self.history = [
            dict(time=d.isoformat(), values=row, pred=[number(x) for x in y])
            for d, row, y in zip(dates, inputs, pred)
        ][-49:]
        if np.isfinite(pred[-1]).any():
            self.last_forecast = timestamp()
        return True

    def status(self):
        age = round(time.monotonic() - self.updated, 1) if self.updated else None
        connected = self.mode in ("websocket", "http") and age is not None and age < 30
        ready = (
            sum(p is not None for p in self.history[-1]["pred"]) if self.history else 0
        )
        return dict(
            model_loaded=True,
            consumer_connected=connected,
            transport=self.mode,
            source_session_id=self.session,
            last_sequence=self.seq,
            buffer_hours=len(self.rows),
            buffer_ready_stations=ready,
            latest_forecast_at=self.last_forecast,
            age_seconds=age,
            status=(
                "reconnecting"
                if not connected
                else (
                    "warming_up"
                    if len(self.rows) < 25
                    else "ready" if ready == 12 else "partial"
                )
            ),
        )

    def forecasts(self):
        if not self.history:
            return []
        h = self.history[-1]
        target = (datetime.fromisoformat(h["time"]) + timedelta(hours=1)).isoformat()
        return [
            dict(
                station=s,
                observation_time=h["time"],
                forecast_time=target,
                observed_pm25=h["values"][i][0],
                predicted_pm25=p,
                horizon_hours=1,
                model_version=self.meta["version"],
                source_session_id=self.session,
                source_sequence=self.seq,
            )
            for i, (s, p) in enumerate(zip(STATIONS, h["pred"]))
            if p is not None
        ]


async def backfill(client, state):
    r = await client.get(LIVE)
    r.raise_for_status()
    info = r.json()
    latest = info["current_sequence"]
    if latest is None:
        return
    start = max(-1, latest - 80)
    if info["session_id"] == state.session and latest >= state.seq:
        start = max(start, state.seq)
    r = await client.get(
        LIVE + "/events", params={"after_sequence": start, "limit": 150}
    )
    if r.status_code in (404, 409, 410, 422):
        r = await client.get(LIVE + "/latest")
        r.raise_for_status()
        state.ingest([r.json()])
    else:
        r.raise_for_status()
        state.ingest(r.json()["events"])
    state.mode = "http"


async def consume(state):
    wait = 1
    async with httpx.AsyncClient(timeout=50, follow_redirects=True) as client:
        while True:
            try:
                await backfill(client, state)
                async with websockets.connect(
                    WS + "/ws/v1/live", open_timeout=12, ping_interval=20
                ) as ws:
                    state.mode = "websocket"
                    while True:
                        event = json.loads(await asyncio.wait_for(ws.recv(), 22))
                        if "observations" not in event:
                            continue
                        if (
                            event["session_id"] != state.session
                            or event["sequence"] > state.seq + 1
                        ):
                            await backfill(client, state)
                            if event["session_id"] != state.session:
                                continue
                        state.ingest([event])
                        state.mode = "websocket"
                        wait = 1
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning("Stream retry: %s", type(exc).__name__)
                state.mode = "reconnecting"
                for _ in range(wait):
                    try:
                        await backfill(client, state)
                    except Exception:
                        state.mode = "reconnecting"
                        await asyncio.sleep(wait)
                        break
                    await asyncio.sleep(3)
                wait = min(16, wait * 2)


@asynccontextmanager
async def lifespan(app):
    app.state.s = State()
    task = (
        asyncio.create_task(consume(app.state.s))
        if os.getenv("OFFLINE") != "1"
        else None
    )
    try:
        yield
    finally:
        if task:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task


app = FastAPI(title="Beijing Air · DA3", version="1.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


@app.get("/", include_in_schema=False)
async def home():
    return FileResponse(ROOT / "static/index.html")


@app.get("/health")
@app.get("/api/v1/status")
async def status():
    return app.state.s.status()


@app.get("/api/v1/model")
async def model():
    return app.state.s.meta


@app.get("/api/v1/forecasts/latest")
async def forecasts():
    rows = app.state.s.forecasts()
    return dict(generated_at=app.state.s.last_forecast, count=len(rows), forecasts=rows)


@app.get("/api/v1/forecasts/{station}")
async def station_forecast(station: str):
    if station not in STATIONS:
        raise HTTPException(404, "Unknown station")
    return next(
        (r for r in app.state.s.forecasts() if r["station"] == station),
        dict(
            station=station, predicted_pm25=None, status=app.state.s.status()["status"]
        ),
    )


@app.get("/api/v1/observations/latest")
async def observations():
    h = app.state.s.history
    if not h:
        return dict(observations=[])
    return dict(
        source_datetime=h[-1]["time"],
        observations=[
            dict(station=s, **dict(zip(FIELDS, row)))
            for s, row in zip(STATIONS, h[-1]["values"])
        ],
    )


@app.get("/api/v1/dashboard")
async def dashboard():
    return dict(status=app.state.s.status(), history=app.state.s.history)
