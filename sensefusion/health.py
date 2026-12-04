"""Health monitor: detects missing / frozen / noisy / inconsistent sensors
and assigns each a reliability score in [0, 1]."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .config import FREEZE_STEPS, HEALTH_WINDOW, NOISE_RATIO_LIMIT, SENSORS


@dataclass
class SensorHealth:
    status: str            # OK | MISSING | FROZEN | NOISY | INCONSISTENT
    reliability: float     # 0..1 (before recalibration warm-up)
    volatility_ratio: float
    consistency_z: float
    reason: str


class HealthMonitor:
    def __init__(self, models):
        self.m = models
        self.hist = {s: deque(maxlen=HEALTH_WINDOW) for s in SENSORS}
        self.missing_run = {s: 0 for s in SENSORS}
        self.consistency_ema = {s: 0.0 for s in SENSORS}
        self.flagged = {s: False for s in SENSORS}   # hysteresis: no flapping

    def update_consistency(self, sensor: str, z: float | None) -> None:
        """z = mean |observed - reconstructed-from-others| / predicted std."""
        if z is None:
            return
        self.consistency_ema[sensor] = 0.8 * self.consistency_ema[sensor] + 0.2 * z

    def _expected_volatility(self, feats, belief):
        """Normal step-to-step volatility given the believed state: an alarm
        is naturally more variable than a quiet room, so the 'normal' level
        must be state-conditional (otherwise every loud event looks noisy)."""
        if belief is None:
            return np.array([self.m.feat_diff_std[f] for f in feats])
        from .config import ALL_FEATURES
        idx = [ALL_FEATURES.index(f) for f in feats]
        var = belief @ (2.0 * self.m.state_stds[:, idx] ** 2)
        return np.sqrt(var)

    def assess(self, reading: dict, belief=None) -> dict[str, SensorHealth]:
        out = {}
        for s, feats in SENSORS.items():
            vals = np.array([reading.get(f, np.nan) for f in feats], float)

            if np.any(np.isnan(vals)):
                self.missing_run[s] += 1
                self.hist[s].clear()
                out[s] = SensorHealth("MISSING", 0.0, 0.0, 0.0,
                                      f"no data for {self.missing_run[s]} step(s)")
                continue
            self.missing_run[s] = 0
            self.hist[s].append(vals)
            h = np.array(self.hist[s])

            # frozen: last FREEZE_STEPS readings bit-identical
            if len(h) >= FREEZE_STEPS and np.all(np.ptp(h[-FREEZE_STEPS:], axis=0) < 1e-9):
                out[s] = SensorHealth("FROZEN", 0.05, 0.0, 0.0,
                                      f"identical readings for {FREEZE_STEPS}+ steps")
                continue

            # noisy: step-to-step volatility vs. normal volatility
            ratio = 1.0
            if len(h) >= 4:
                d = np.diff(h, axis=0)
                base = self._expected_volatility(feats, belief)
                vol = np.median(np.abs(d), axis=0) * 1.4826
                ratio = float(np.median(vol / base))
            cz = self.consistency_ema[s]

            # hysteresis: once flagged, the sensor must look clearly healthy
            # (not just borderline) before it is trusted again
            k = 0.6 if self.flagged[s] else 1.0
            noise_lim, cz_lim = NOISE_RATIO_LIMIT * k, 2.5 * k
            rel = 1.0
            status, reason = "OK", "nominal"
            if ratio > noise_lim:
                rel = float(np.clip((noise_lim / ratio) ** 2, 0.02, 1.0))
                status, reason = "NOISY", f"volatility {ratio:.1f}x normal"
            if cz > cz_lim:
                rel_c = float(np.clip(np.exp(-(cz - cz_lim) / 1.5), 0.02, 1.0))
                if rel_c < rel:
                    rel = rel_c
                    status = "INCONSISTENT" if status == "OK" else status
                    reason = f"disagrees with other sensors (z={cz:.1f})"
            self.flagged[s] = rel < 0.3
            out[s] = SensorHealth(status, rel, ratio, cz, reason)
        return out
