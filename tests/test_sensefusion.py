"""Test-suite: one test per required capability of the problem statement.

Run:  pytest -q
"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sensefusion import FaultInjector, SenseFusionEngine, World, load_or_train  # noqa: E402
from sensefusion.config import SENSORS  # noqa: E402


@pytest.fixture(scope="module")
def models():
    return load_or_train(verbose=False)


def run(models, schedule, steps=200, seed=3):
    """schedule: {step: {sensor: mode}}. Returns (outputs, truths, engine)."""
    world, inj = World(seed), FaultInjector(seed + 1)
    eng = SenseFusionEngine(models, seed=seed)
    outs, truths = [], []
    for t in range(steps):
        for s, mode in schedule.get(t, {}).items():
            inj.set_mode(s, mode)
        truth, clean = world.step()
        outs.append(eng.step(inj.apply(clean)))
        truths.append(truth)
    return outs, truths, eng


def acc(outs, truths, a, b):
    return np.mean([o["state"] == t for o, t in zip(outs[a:b], truths[a:b])])


# 1. Detect missing or degraded modalities --------------------------------
@pytest.mark.parametrize("mode,expected", [("dropout", {"MISSING"}),
                                           ("freeze", {"FROZEN"}),
                                           ("noise", {"NOISY", "INCONSISTENT"})])
def test_detects_faults(models, mode, expected):
    outs, _, _ = run(models, {50: {"microphone": mode}}, steps=150)
    statuses = [o["sensors"]["microphone"]["status"] for o in outs[70:150]]
    share = np.mean([s in expected for s in statuses])
    assert share > 0.8, (mode, share)


def test_healthy_sensors_mostly_ok(models):
    outs, _, _ = run(models, {}, steps=300)
    ok = np.mean([o["sensors"][s]["tag"] == "OBSERVED" for o in outs for s in SENSORS])
    assert ok > 0.93


# 2. Estimate reliability --------------------------------------------------
def test_reliability_drops_for_faulty_sensor(models):
    outs, _, _ = run(models, {50: {"camera": "noise"}}, steps=150)
    healthy = np.mean([o["sensors"]["camera"]["reliability"] for o in outs[20:50]])
    faulty = np.mean([o["sensors"]["camera"]["reliability"] for o in outs[70:150]])
    assert faulty < 0.5 * healthy


# 3. Reconstruct missing information & keep operating ---------------------
def test_keeps_working_with_two_sensors_down(models):
    outs, truths, _ = run(models, {50: {"camera": "dropout", "microphone": "dropout"}},
                          steps=400)
    assert acc(outs, truths, 60, 400) > 0.8


def test_reconstruction_close_to_truth(models):
    world, inj = World(9), FaultInjector(10)
    eng = SenseFusionEngine(models, seed=9)
    inj.set_mode("microphone", "dropout")
    errs = []
    for _ in range(300):
        _, clean = world.step()
        o = eng.step(inj.apply(clean))
        v = o["sensors"]["microphone"]["features"]["sound_db"]["value"]
        errs.append(abs(v - clean["sound_db"]) / models.feat_std["sound_db"])
    assert np.mean(errs) < 0.5          # within half a standard deviation


# 4. Quantify uncertainty --------------------------------------------------
def test_inferred_values_have_larger_uncertainty(models):
    outs, _, _ = run(models, {50: {"vibration": "dropout"}}, steps=120)
    obs = outs[40]["sensors"]["vibration"]["features"]["vib_amp"]["uncertainty"]
    inf = outs[100]["sensors"]["vibration"]["features"]["vib_amp"]["uncertainty"]
    assert inf > 3 * obs


def test_uncertainty_grows_when_everything_fails(models):
    outs, _, _ = run(models, {50: {s: "dropout" for s in SENSORS}}, steps=200)
    before = np.mean([o["uncertainty"] for o in outs[20:50]])
    after = np.mean([o["uncertainty"] for o in outs[150:200]])
    assert after > before + 0.2


# 5. Never present inference as observation --------------------------------
def test_missing_sensor_never_tagged_observed(models):
    outs, _, _ = run(models, {30: {"camera": "dropout"}}, steps=120)
    for o in outs[30:]:
        cam = o["sensors"]["camera"]
        assert cam["tag"] == "INFERRED"
        for f in cam["features"].values():
            assert f["source"] == "INFERRED"
            assert f["raw"] is None
            assert f["uncertainty"] > 0 and not math.isnan(f["value"])
    assert "inferred" in outs[-1]["alert"]["basis"]


# 6. Recalibrate when the sensor returns ------------------------------------
def test_recalibration_after_recovery(models):
    outs, _, eng = run(models, {40: {"camera": "dropout"}, 120: {"camera": "ok"}},
                       steps=200)
    kinds = [e.kind for e in eng.events if e.sensor == "camera"]
    assert "failure" in kinds and "recovery" in kinds and "recalibrated" in kinds
    trust = [o["sensors"]["camera"]["trust"] for o in outs[120:135]]
    assert trust[0] < trust[-1]                      # gradual warm-up
    assert outs[-1]["sensors"]["camera"]["tag"] == "OBSERVED"
    assert len(eng.recon_errors["camera"]) == 1      # error measured at recovery


def test_api_infer_handles_missing_values():
    from fastapi.testclient import TestClient
    import api
    c = TestClient(api.app)
    r = c.post("/infer", json={"sound_db": 70, "pitch_hz": 400,
                               "vib_amp": 0.7, "vib_freq": 12})   # camera missing
    assert r.status_code == 200
    body = r.json()
    assert body["sensors"]["camera"]["tag"] == "INFERRED"
    assert body["sensors"]["microphone"]["tag"] == "OBSERVED"
