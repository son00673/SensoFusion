"""SenseFusion engine: the full per-step pipeline.

    raw reading
      -> HealthMonitor        (missing / frozen / noisy / inconsistent, reliability)
      -> Recalibrator         (warm-up trust after recovery, bias + uncertainty correction)
      -> Reconstruction       (cross-modal RF  (+)  historical state prior, precision-weighted)
      -> Fusion               (Monte-Carlo through classifier  x  temporal Bayesian prior)
      -> Tagged output        (every value marked OBSERVED / DEGRADED / INFERRED)
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .config import (ALL_FEATURES, MC_SAMPLES, RECAL_WARMUP_STEPS, SENSORS,
                     STATE_ALERTS, STATES)
from .health import HealthMonitor

OBSERVED_TRUST = 0.85   # trust >= this  -> value used as observed
USABLE_TRUST = 0.30     # trust <  this  -> value fully inferred
SOURCE_TRUST = 0.60     # sensors trusted enough to reconstruct others


@dataclass
class RecalState:
    warmup_left: int = 0
    bias: np.ndarray | None = None          # learned obs - recon offset
    unc_scale: float = 1.0                  # inflates reconstruction std
    last_inferred: np.ndarray | None = None
    last_inferred_std: np.ndarray | None = None
    was_usable: bool = True
    outage_steps: int = 0
    last_outage: int = 0


@dataclass
class Event:
    t: int
    sensor: str
    kind: str
    message: str


@dataclass
class SenseFusionEngine:
    models: object
    seed: int = 0
    t: int = 0
    belief: np.ndarray = field(init=False)
    events: deque = field(default_factory=lambda: deque(maxlen=200))

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        self.health = HealthMonitor(self.models)
        self.belief = np.ones(len(STATES)) / len(STATES)
        self.recal = {s: RecalState(bias=np.zeros(len(f))) for s, f in SENSORS.items()}
        self.recon_errors = {s: [] for s in SENSORS}   # z-errors measured at recovery

    # ------------------------------------------------------------------ utils
    def _feat_std(self, sensor):
        return np.array([self.models.feat_std[f] for f in SENSORS[sensor]])

    def _log(self, sensor, kind, msg):
        self.events.appendleft(Event(self.t, sensor, kind, msg))

    def _reconstruct(self, sensor, sources, prior_belief):
        """Precision-weighted combination of cross-modal regression and
        the historical (state-belief) estimate."""
        rc = self.recal[sensor]
        mu_h, sd_h = self.models.history_estimate(sensor, prior_belief)
        rec = self.models.reconstructor_for(sensor, sources)
        if rec is None:
            self._raw_recon = None
            return mu_h, sd_h * rc.unc_scale, [], "history"
        x = np.array([self._last_vals[f] for s in rec.inputs for f in SENSORS[s]])
        mu_r, sd_r = rec.predict(x)
        self._raw_recon = (mu_r.copy(), sd_r.copy())   # reused for consistency check
        mu_r = mu_r + rc.bias
        sd_r = sd_r * rc.unc_scale
        w_r, w_h = 1 / sd_r ** 2, 1 / sd_h ** 2
        mu = (w_r * mu_r + w_h * mu_h) / (w_r + w_h)
        sd = np.sqrt(1 / (w_r + w_h))
        return mu, sd, list(rec.inputs), "cross-modal+history"

    def _consistency(self, sensor, obs, sources):
        """How well does this sensor agree with each trusted sensor on its own?
        Returns the *minimum* z over single-source reconstructions: if any one
        trusted sensor agrees, this sensor is probably fine (and a different
        sensor is the culprit). Drift/miscalibration disagrees with all."""
        zs = []
        for q in sources:
            rec = self.models.reconstructor_for(sensor, [q])
            if rec is None:
                continue
            x = np.array([self._last_vals[f] for f in SENSORS[q]])
            mu, sd = rec.predict(x)
            zs.append(float(np.mean(np.abs(obs - (mu + self.recal[sensor].bias)) / sd)))
        return min(zs) if zs else None

    # ------------------------------------------------------------------- step
    def step(self, reading: dict) -> dict:
        self.t += 1
        m = self.models
        prior = self.belief @ m.transition            # predicted belief (history)
        health = self.health.assess(reading, prior)

        # ---- 1. trust = reliability x recalibration warm-up
        trust = {}
        for s, h in health.items():
            rc = self.recal[s]
            usable_now = h.reliability >= USABLE_TRUST
            if usable_now and not rc.was_usable:
                # longer outages -> longer warm-up (a 1-step blip needs little)
                rc.warmup_left = int(min(RECAL_WARMUP_STEPS, 2 * rc.outage_steps))
                self._on_recovery(s, reading)
            if not usable_now:
                rc.outage_steps += 1
                # log once; ignore 1-2 step blips unless the sensor is truly silent
                if rc.outage_steps == (1 if h.status == "MISSING" else 3):
                    self._log(s, "failure", f"{s} {h.status.lower()}: {h.reason} "
                                            f"-> switching to AI reconstruction")
            else:
                rc.outage_steps = 0
            rc.was_usable = usable_now
            ramp = 1.0
            if rc.warmup_left > 0:
                ramp = 0.3 + 0.7 * (1 - rc.warmup_left / RECAL_WARMUP_STEPS)
                rc.warmup_left -= 1
                if rc.warmup_left == 0 and rc.last_outage >= 3:
                    self._log(s, "recalibrated", f"{s} fully trusted again")
            trust[s] = h.reliability * ramp

        self._last_vals = {f: reading.get(f, np.nan) for f in ALL_FEATURES}
        sources_all = [s for s in SENSORS if trust[s] >= SOURCE_TRUST]

        # ---- 2. per-sensor estimate + tagging
        fused_vals, fused_std, fixed = {}, {}, {}
        sensors_out = {}
        for s, feats in SENSORS.items():
            obs = np.array([reading.get(f, np.nan) for f in feats], float)
            srcs = [x for x in sources_all if x != s]
            mu_rec, sd_rec, used, method = self._reconstruct(s, srcs, prior)
            tr = trust[s]
            if tr >= OBSERVED_TRUST:
                tag, val, sd = "OBSERVED", obs, self._feat_std(s) * 0.02
            elif tr >= USABLE_TRUST:
                tag = "DEGRADED"
                obs_sd = self._feat_std(s) * max(1.0, health[s].volatility_ratio) * 0.5
                w_o, w_r = tr / obs_sd ** 2, (1 - tr) / sd_rec ** 2
                val = (w_o * obs + w_r * mu_rec) / (w_o + w_r)
                sd = np.sqrt(1 / (w_o + w_r))
            else:
                tag, val, sd = "INFERRED", mu_rec, sd_rec
                rc = self.recal[s]
                rc.last_inferred, rc.last_inferred_std = mu_rec.copy(), sd_rec.copy()

            # cross-modal consistency check (runs even while the sensor is
            # excluded, so a sensor wrongly flagged can earn its trust back)
            if srcs and not np.any(np.isnan(obs)):
                z = self._consistency(s, obs, srcs)
                if z is not None:
                    self.health.update_consistency(s, min(z, 20.0))
            # online bias learning while healthy
            if tag != "INFERRED" and srcs and not np.any(np.isnan(obs)):
                if self._raw_recon is not None:
                    mu_r, sd_r = self._raw_recon
                    if tag == "OBSERVED" and health[s].status == "OK":
                        rc = self.recal[s]
                        rc.bias = np.clip(0.995 * rc.bias + 0.005 * (obs - mu_r),
                                          -0.5 * self._feat_std(s), 0.5 * self._feat_std(s))

            for i, f in enumerate(feats):
                fused_vals[f], fused_std[f] = float(val[i]), float(sd[i])
                fixed[f] = tag == "OBSERVED"
            sensors_out[s] = {
                "status": "RECOVERING" if self.recal[s].warmup_left > 0 and
                          health[s].status == "OK" else health[s].status,
                "reliability": round(float(health[s].reliability), 3),
                "trust": round(float(tr), 3),
                "tag": tag,
                "reason": health[s].reason,
                "outage_steps": self.recal[s].outage_steps,
                "features": {
                    f: {"value": round(float(val[i]), 3),
                        "raw": None if np.isnan(obs[i]) else round(float(obs[i]), 3),
                        "uncertainty": round(float(sd[i]), 3),
                        "source": tag,
                        "inferred_from": used if tag != "OBSERVED" else [],
                        "method": method if tag != "OBSERVED" else "sensor"}
                    for i, f in enumerate(feats)},
            }

        # ---- 3. Monte-Carlo fusion through the classifier
        mean = np.array([fused_vals[f] for f in ALL_FEATURES])
        std = np.array([0.0 if fixed[f] else fused_std[f] for f in ALL_FEATURES])
        samples = mean + self.rng.standard_normal((MC_SAMPLES, len(mean))) * std
        probs = m.classify(samples)                       # (MC, n_states)
        order = [list(m.classifier.classes_).index(s) for s in STATES]
        probs = probs[:, order]
        lik = probs.mean(axis=0) + 1e-3
        mc_spread = float(probs.std(axis=0).max())

        mean_trust = float(np.mean(list(trust.values())))
        # low trust -> lean on history. With no usable sensor at all, the
        # "reconstructions" come purely from the prior, so they carry no new
        # evidence: alpha = 0 lets the belief honestly decay toward uncertainty.
        alpha = 0.4 + 0.6 * mean_trust if sources_all else 0.0
        post = (lik ** alpha) * prior
        post /= post.sum()
        self.belief = post

        k = int(np.argmax(post))
        entropy = float(-(post * np.log(post + 1e-12)).sum() / np.log(len(STATES)))
        icon, text, level = STATE_ALERTS[STATES[k]]
        inferred_sensors = [s for s, o in sensors_out.items() if o["tag"] != "OBSERVED"]

        return {
            "t": self.t,
            "state": STATES[k],
            "confidence": round(float(post[k]), 3),
            "uncertainty": round(entropy, 3),
            "mc_spread": round(mc_spread, 3),
            "probabilities": {s: round(float(p), 4) for s, p in zip(STATES, post)},
            "alert": {"icon": icon, "text": text, "level": level,
                      "basis": "observed" if not inferred_sensors else
                               f"partly AI-inferred ({', '.join(inferred_sensors)})"},
            "sensors": sensors_out,
        }

    # --------------------------------------------------------- recalibration
    def _on_recovery(self, s, reading):
        rc = self.recal[s]
        rc.last_outage = rc.outage_steps
        obs = np.array([reading[f] for f in SENSORS[s]], float)
        msg = f"{s} back online after {rc.outage_steps} steps"
        if rc.last_inferred is not None and not np.any(np.isnan(obs)):
            z = np.abs(obs - rc.last_inferred) / np.maximum(rc.last_inferred_std, 1e-6)
            zmean = float(z.mean())
            nerr = float(np.mean(np.abs(obs - rc.last_inferred) / self._feat_std(s)))
            self.recon_errors[s].append(zmean)
            # adapt uncertainty: errors bigger than predicted -> widen bands
            if zmean > 1.5:
                rc.unc_scale = float(min(3.0, rc.unc_scale * 1.25))
            elif zmean < 0.7:
                rc.unc_scale = float(max(0.7, rc.unc_scale * 0.92))
            msg += (f"; last reconstruction error = {nerr:.2f} sd "
                    f"(z={zmean:.2f}), uncertainty scale -> {rc.unc_scale:.2f}; "
                    f"warming up trust over {RECAL_WARMUP_STEPS} steps")
        if rc.outage_steps >= 3:
            self._log(s, "recovery", msg)
        rc.last_inferred = None
