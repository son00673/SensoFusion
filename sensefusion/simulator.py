"""Sensor world simulator with controllable fault injection.

Because we generate the data, we always know the ground-truth state, which
lets us measure how well SenseFusion copes with failures.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (ALL_FEATURES, SENSORS, STATE_MEAN_DURATION,
                     STATE_PROFILES, STATES)

FAULT_MODES = ["ok", "dropout", "noise", "freeze", "drift"]


class World:
    """Generates a ground-truth state sequence with Markov dwell times."""

    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)
        self.state = "quiet"
        self.remaining = self._dwell(self.state)

    def _dwell(self, state: str) -> int:
        return max(3, int(self.rng.exponential(STATE_MEAN_DURATION[state])))

    def _next_state(self) -> str:
        # quiet is the "hub" state; events usually return to quiet
        if self.state != "quiet" and self.rng.random() < 0.6:
            return "quiet"
        choices = [s for s in STATES if s != self.state]
        return str(self.rng.choice(choices))

    def step(self) -> tuple[str, dict]:
        if self.remaining <= 0:
            self.state = self._next_state()
            self.remaining = self._dwell(self.state)
        self.remaining -= 1
        mean, std = (np.array(v, float) for v in STATE_PROFILES[self.state])
        x = self.rng.normal(mean, std)
        x[0] = np.clip(x[0], 0, 1)          # motion
        x[1] = max(0.0, x[1])               # people
        x[5] = max(0.0, x[5])               # vib_amp
        x[6] = max(0.0, x[6])               # vib_freq
        return self.state, dict(zip(ALL_FEATURES, x))


class FaultInjector:
    """Applies a per-sensor fault mode to clean readings."""

    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)
        self.modes = {s: "ok" for s in SENSORS}
        self._frozen: dict[str, dict] = {}
        self._drift: dict[str, float] = {s: 0.0 for s in SENSORS}

    def set_mode(self, sensor: str, mode: str) -> None:
        assert mode in FAULT_MODES, mode
        if mode != "freeze":
            self._frozen.pop(sensor, None)
        if mode != "drift":
            self._drift[sensor] = 0.0
        self.modes[sensor] = mode

    def apply(self, reading: dict) -> dict:
        out = dict(reading)
        for sensor, feats in SENSORS.items():
            mode = self.modes[sensor]
            if mode == "dropout":
                for f in feats:
                    out[f] = np.nan
            elif mode == "noise":
                for f in feats:
                    scale = abs(reading[f]) * 0.9 + 1.0
                    out[f] = reading[f] + self.rng.normal(0, scale)
            elif mode == "freeze":
                if sensor not in self._frozen:
                    self._frozen[sensor] = {f: reading[f] for f in feats}
                out.update(self._frozen[sensor])
            elif mode == "drift":
                self._drift[sensor] += 0.02
                for f in feats:
                    out[f] = reading[f] * (1 + self._drift[sensor])
        return out


def generate_dataset(n_steps: int = 12000, seed: int = 0) -> pd.DataFrame:
    """Clean training data (no faults) with ground-truth labels."""
    world = World(seed)
    rows = []
    for t in range(n_steps):
        state, x = world.step()
        rows.append({"t": t, "state": state, **x})
    return pd.DataFrame(rows)
