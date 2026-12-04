"""SenseFusion REST API (FastAPI).

Run:   uvicorn api:app --reload --port 8000
Docs:  http://localhost:8000/docs

POST /infer   send one time-step of raw readings (null / missing = sensor down)
POST /reset   clear the engine's history
GET  /simulate?steps=N&camera=dropout   run the built-in simulator
"""
from __future__ import annotations

from typing import Optional

from fastapi import FastAPI, Query
from pydantic import BaseModel

from sensefusion import FaultInjector, SenseFusionEngine, World, load_or_train
from sensefusion.config import ALL_FEATURES

app = FastAPI(title="SenseFusion API",
              description="Missing-sensor intelligence: every output value is tagged "
                          "OBSERVED, DEGRADED or INFERRED with an uncertainty.")
models = load_or_train(verbose=False)
engine = SenseFusionEngine(models)


class Reading(BaseModel):
    motion: Optional[float] = None
    people: Optional[float] = None
    brightness: Optional[float] = None
    sound_db: Optional[float] = None
    pitch_hz: Optional[float] = None
    vib_amp: Optional[float] = None
    vib_freq: Optional[float] = None


@app.get("/")
def root():
    return {"service": "SenseFusion", "features": ALL_FEATURES, "docs": "/docs"}


@app.post("/infer")
def infer(r: Reading):
    reading = {f: (float("nan") if getattr(r, f) is None else getattr(r, f))
               for f in ALL_FEATURES}
    return engine.step(reading)


@app.post("/reset")
def reset():
    global engine
    engine = SenseFusionEngine(models)
    return {"ok": True}


@app.get("/simulate")
def simulate(steps: int = Query(50, ge=1, le=1000), seed: int = 0,
             camera: str = "ok", microphone: str = "ok", vibration: str = "ok"):
    world, inj = World(seed), FaultInjector(seed + 1)
    eng = SenseFusionEngine(models, seed=seed)
    for s, mode in {"camera": camera, "microphone": microphone,
                    "vibration": vibration}.items():
        inj.set_mode(s, mode)
    out, correct = None, 0
    for _ in range(steps):
        truth, clean = world.step()
        out = eng.step(inj.apply(clean))
        correct += out["state"] == truth
    return {"accuracy": correct / steps, "last_output": out,
            "events": [e.__dict__ for e in list(eng.events)[:20]]}
