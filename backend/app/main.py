"""Pulse HTTP API: recovery coaching for demo athletes and activity recognition from motion sensors."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from .coach import Coach
from .engine import Pulse
from .har import WINDOW, count_reps
from .sensors import ACTIVITIES, CHANNELS, FS, LABELS, REP_ACTIVITIES, WORKOUTS

log = logging.getLogger("pulse")
ARTIFACTS = Path(os.getenv("PULSE_ARTIFACTS", Path(__file__).resolve().parents[1] / "artifacts"))
MAX_UPLOAD = 20 * 1024 * 1024
MAX_SECONDS = 30 * 60


class WhatIf(BaseModel):
    minutes: float = Field(ge=0, le=600)
    rpe: float = Field(ge=0, le=10)


class RecordingError(ValueError):
    pass


ALIASES = {
    "t": ["t", "time", "timestamp", "seconds", "seconds_elapsed", "time_s", "elapsed"],
    "acc_x": ["acc_x", "ax", "accel_x", "accelerometer_x", "accx", "x_acc", "userAccelerationX"],
    "acc_y": ["acc_y", "ay", "accel_y", "accelerometer_y", "accy", "y_acc", "userAccelerationY"],
    "acc_z": ["acc_z", "az", "accel_z", "accelerometer_z", "accz", "z_acc", "userAccelerationZ"],
    "gyro_x": ["gyro_x", "gx", "gyroscope_x", "gyrx", "rotationRateX", "rot_x"],
    "gyro_y": ["gyro_y", "gy", "gyroscope_y", "gyry", "rotationRateY", "rot_y"],
    "gyro_z": ["gyro_z", "gz", "gyroscope_z", "gyrz", "rotationRateZ", "rot_z"],
}


def parse_recording(text: str) -> tuple[np.ndarray, dict]:
    """Read a CSV of accelerometer + gyroscope samples and resample it to 50 Hz in g and rad/s."""
    reader = csv.reader(io.StringIO(text))
    try:
        header = [h.strip() for h in next(reader)]
    except StopIteration as e:
        raise RecordingError("The file is empty.") from e
    lower = {h.lower(): i for i, h in enumerate(header)}
    idx = {}
    for name, options in ALIASES.items():
        for o in options:
            if o.lower() in lower:
                idx[name] = lower[o.lower()]
                break
    missing = [c for c in CHANNELS if c not in idx]
    if missing:
        raise RecordingError(
            f"Missing column(s) {', '.join(missing)}. Expected t, acc_x, acc_y, acc_z, gyro_x, "
            f"gyro_y, gyro_z (found: {', '.join(header)})."
        )
    rows = []
    for r in reader:
        try:
            rows.append([float(r[idx[c]]) for c in (["t"] if "t" in idx else []) + CHANNELS])
        except (ValueError, IndexError):
            continue
    if len(rows) < WINDOW:
        raise RecordingError("The recording is too short: it needs at least 3 seconds of samples.")
    data = np.array(rows)
    notes = []
    if "t" in idx:
        t = data[:, 0] - data[0, 0]
        x = data[:, 1:]
        step = np.median(np.diff(t))
        if step > 1e5:  # nanoseconds
            t = t / 1e9
        elif step > 0.5:  # milliseconds (no motion sensor samples slower than 2 Hz)
            t = t / 1e3
        if np.any(np.diff(t) <= 0):
            order = np.argsort(t, kind="stable")
            t, x = t[order], x[order]
            keep = np.concatenate([[True], np.diff(t) > 0])
            t, x = t[keep], x[keep]
        rate = (len(t) - 1) / max(t[-1], 1e-9)
        grid = np.arange(0, t[-1], 1 / FS)
        x = np.column_stack([np.interp(grid, t, x[:, i]) for i in range(6)])
        notes.append(f"Resampled from about {rate:.0f} Hz to {FS} Hz.")
    else:
        x = data
        notes.append(f"No time column; assumed {FS} Hz.")
    if len(x) / FS > MAX_SECONDS:
        raise RecordingError("Recordings are limited to 30 minutes.")
    mag = np.median(np.linalg.norm(x[:, :3], axis=1))
    if mag > 4:  # m/s^2
        x[:, :3] /= 9.81
        notes.append("Converted acceleration from m/s² to g.")
    elif mag < 0.3:
        raise RecordingError(
            "Acceleration looks like it has gravity removed ('user acceleration'). "
            "Export total acceleration including gravity."
        )
    if np.percentile(np.abs(x[:, 3:]), 99) > 20:  # degrees per second
        x[:, 3:] = np.radians(x[:, 3:])
        notes.append("Converted rotation rate from degrees/s to rad/s.")
    return x.astype(np.float32), {"seconds": round(len(x) / FS, 1), "notes": notes}


def plot_signal(x: np.ndarray, every: int = 5) -> dict:
    """Down-sampled signal for charts (10 Hz)."""
    part = x[::every].astype(float)
    return {"hz": FS / every, "acc": np.round(part[:, :3], 3).tolist(), "gyro": np.round(part[:, 3:], 3).tolist()}


def create_app(artifacts: Path = ARTIFACTS) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not (artifacts / "har_cnn.pt").exists():
            raise RuntimeError(f"No trained models in {artifacts}. Run: python -m app.train")
        app.state.pulse = Pulse(artifacts)
        app.state.coach = Coach()
        log.info("Pulse ready (coach: %s)", app.state.coach.mode)
        yield

    app = FastAPI(
        title="Pulse",
        version="1.0.0",
        lifespan=lifespan,
        description="Recovery coaching and activity recognition from wearable data.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in os.getenv("PULSE_CORS_ORIGINS", "http://localhost:3000").split(",")],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def pulse() -> Pulse:
        return app.state.pulse

    def athlete(key: str) -> str:
        if key not in pulse().athletes:
            raise HTTPException(404, f"Unknown athlete '{key}'")
        return key

    @app.get("/health")
    def health():
        return {"status": "ok", "athletes": len(pulse().athletes), "coach": app.state.coach.mode}

    @app.get("/athletes")
    def athletes():
        return pulse().list()

    @app.get("/athletes/{key}/today")
    def today(key: str):
        return pulse().today(athlete(key))

    @app.get("/athletes/{key}/trends")
    def trends(key: str, days: int = Query(90, ge=14, le=210)):
        return pulse().trends(athlete(key), days)

    @app.post("/athletes/{key}/whatif")
    def whatif(key: str, body: WhatIf):
        a, f = pulse()._get(athlete(key))
        ev = pulse().evaluate(a, f, body.minutes, body.rpe)
        ev.pop("_feats")
        return ev

    @app.post("/athletes/{key}/coach")
    async def coach(key: str):
        facts = pulse().coach_facts(athlete(key))
        try:
            note = await run_in_threadpool(app.state.coach.write, facts)
        except Exception as e:
            log.exception("Coach failed")
            raise HTTPException(502, "The AI coach is unavailable right now.") from e
        pulse().coach_notes[key] = note
        return note

    @app.get("/model")
    def model():
        return pulse().metrics

    # Activity recognition ----------------------------------------------------------------------

    @app.get("/live/workouts")
    def workouts():
        return [
            {
                "key": k,
                "name": w["name"],
                "seconds": sum(s for _, s in w["plan"]),
                "activities": list(dict.fromkeys(a for a, _ in w["plan"])),
            }
            for k, w in WORKOUTS.items()
        ]

    @app.get("/live/{key}.csv", response_class=PlainTextResponse)
    def workout_csv(key: str):
        try:
            x, _ = pulse().demo_recording(key)
        except KeyError as e:
            raise HTTPException(404, "Unknown workout") from e
        buf = io.StringIO()
        buf.write("t," + ",".join(CHANNELS) + "\n")
        for i, row in enumerate(x):
            buf.write(f"{i / FS:.2f}," + ",".join(f"{v:.4f}" for v in row) + "\n")
        return PlainTextResponse(
            buf.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="pulse-{key}.csv"'},
        )

    @app.get("/live/stream")
    async def stream(
        workout: str = "circuit", speed: float = Query(4, ge=1, le=16), subject: int = Query(101, ge=100, le=999)
    ):
        if workout not in WORKOUTS:
            raise HTTPException(404, "Unknown workout")
        x, truth = pulse().demo_recording(workout, subject)
        rec = pulse().recognizer
        k = len(ACTIVITIES)
        trans = np.full((k, k), 0.02 / (k - 1))
        np.fill_diagonal(trans, 0.98)

        async def events():
            belief = np.full(k, 1 / k)
            chunk = FS // 2
            seg_start, current = 0, None
            segments: list[dict] = []
            start = {"seconds": len(x) / FS, "labels": LABELS, "activities": ACTIVITIES}
            yield f"event: start\ndata: {json.dumps(start)}\n\n"
            for end in range(chunk, len(x) + 1, chunk):
                await asyncio.sleep(0.5 / speed)
                part = x[end - chunk : end : 5].astype(float)
                payload = {
                    "t": end / FS,
                    "acc": np.round(part[:, :3], 3).tolist(),
                    "gyro": np.round(part[:, 3:], 3).tolist(),
                }
                if end >= WINDOW:
                    proba = rec.predict_proba(x[None, end - WINDOW : end].transpose(0, 2, 1))[0]
                    belief = (belief @ trans) * proba  # online HMM filter: smooths without looking ahead
                    belief /= belief.sum()
                    label = int(belief.argmax())
                    if label != current:
                        if current is not None:
                            segments.append(
                                {"activity": ACTIVITIES[current], "start": seg_start / FS, "end": (end - chunk) / FS}
                            )
                        current, seg_start = label, max(end - chunk, 0) if current is not None else 0
                    activity = ACTIVITIES[label]
                    reps = count_reps(x[seg_start:end])["reps"] if activity in REP_ACTIVITIES else None
                    payload.update(
                        {
                            "proba": dict(zip(ACTIVITIES, np.round(proba.astype(float), 3).tolist(), strict=True)),
                            "current": activity,
                            "confidence": round(float(belief[label]), 3),
                            "segment_start": seg_start / FS,
                            "reps": reps,
                        }
                    )
                truth_now = next((s["activity"] for s in truth if s["start"] <= end / FS - 0.25 < s["end"]), None)
                payload["truth"] = truth_now
                yield f"event: tick\ndata: {json.dumps(payload)}\n\n"
            final = await run_in_threadpool(pulse().recognise, x, truth)
            final.pop("windows", None)
            yield f"event: done\ndata: {json.dumps(final)}\n\n"

        return StreamingResponse(
            events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        )

    @app.post("/recognize")
    async def recognize(file: UploadFile = File(...)):
        data = await file.read(MAX_UPLOAD + 1)
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "File is larger than 20 MB")
        try:
            x, info = parse_recording(data.decode("utf-8-sig", errors="replace"))
        except RecordingError as e:
            raise HTTPException(422, str(e)) from e
        result = await run_in_threadpool(pulse().recognise, x)
        result.pop("windows", None)
        return {**result, "recording": info, "signal": plot_signal(x)}

    return app


app = create_app()
