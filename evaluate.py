"""Benchmark SenseFusion against naive baselines under sensor failures.

Each scenario: 150 healthy steps -> 300 steps with a fault -> 150 healthy
steps (tests recovery). Repeated over several seeds.

Baselines
  * naive       : missing values -> training mean, faulty values used as-is
  * hold_last   : missing values -> last valid reading, no health checks
Metrics
  * accuracy during the fault window and overall
  * ECE  (expected calibration error: is the confidence honest?)
  * conf_when_wrong (lower is better: does it know when it doesn't know?)
  * fault_detect  (% of fault steps where the faulty sensor is NOT shown as observed)
  * false_flag    (% of healthy-sensor steps wrongly not shown as observed)
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from sensefusion import FaultInjector, SenseFusionEngine, World, load_or_train
from sensefusion.config import ALL_FEATURES, SENSORS, STATES

SCENARIOS = {
    "all_healthy": {},
    "camera_dropout": {"camera": "dropout"},
    "microphone_noise": {"microphone": "noise"},
    "vibration_frozen": {"vibration": "freeze"},
    "microphone_drift": {"microphone": "drift"},
    "camera+microphone_dropout": {"camera": "dropout", "microphone": "dropout"},
    "all_sensors_dropout": {"camera": "dropout", "microphone": "dropout",
                            "vibration": "dropout"},
}
PRE, FAULT, POST = 150, 300, 150


def ece(conf, correct, bins=10):
    conf, correct = np.asarray(conf), np.asarray(correct, float)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            e += mask.mean() * abs(conf[mask].mean() - correct[mask].mean())
    return e


def run(models, faults: dict, seed: int):
    world, inj = World(seed), FaultInjector(seed + 1)
    eng = SenseFusionEngine(models, seed=seed)
    means = np.array([models.feat_mean[f] for f in ALL_FEATURES])
    last = means.copy()
    classes = list(models.classifier.classes_)
    rec = []
    for t in range(PRE + FAULT + POST):
        phase = "fault" if PRE <= t < PRE + FAULT else ("pre" if t < PRE else "post")
        for s in SENSORS:
            desired = faults.get(s, "ok") if phase == "fault" else "ok"
            if inj.modes[s] != desired:
                inj.set_mode(s, desired)
        truth, clean = world.step()
        reading = inj.apply(clean)
        x = np.array([reading[f] for f in ALL_FEATURES], float)

        out = eng.step(reading)

        naive_x = np.where(np.isnan(x), means, x)
        p = models.classifier.predict_proba(naive_x[None])[0]
        hold_x = np.where(np.isnan(x), last, x)
        last = hold_x
        q = models.classifier.predict_proba(hold_x[None])[0]

        tags = {s: out["sensors"][s]["tag"] for s in SENSORS}
        rec.append({
            "t": t, "phase": phase, "truth": truth,
            "sf_pred": out["state"], "sf_conf": out["confidence"],
            "naive_pred": classes[int(p.argmax())], "naive_conf": float(p.max()),
            "hold_pred": classes[int(q.argmax())], "hold_conf": float(q.max()),
            **{f"tag_{s}": tags[s] for s in SENSORS},
        })
    return pd.DataFrame(rec)


def summarise(df, faults):
    rows = {}
    fw = df[df.phase == "fault"]
    for name in ["sf", "naive", "hold"]:
        correct = df[f"{name}_pred"] == df.truth
        fcorrect = fw[f"{name}_pred"] == fw.truth
        wrong = df[~correct]
        rows[name] = {
            "acc_fault": fcorrect.mean(),
            "acc_overall": correct.mean(),
            "ece": ece(df[f"{name}_conf"], correct),
            "conf_when_wrong": wrong[f"{name}_conf"].mean() if len(wrong) else 0.0,
        }
    faulty = list(faults)
    healthy_cells = []
    for s in SENSORS:
        if s in faulty:
            continue
        healthy_cells.append(df[f"tag_{s}"] != "OBSERVED")
    pre_post = df[df.phase != "fault"]
    for s in faulty:
        healthy_cells.append(pre_post[f"tag_{s}"] != "OBSERVED")
    rows["sf"]["fault_detect"] = (np.mean([(fw[f"tag_{s}"] != "OBSERVED").mean()
                                           for s in faulty]) if faulty else np.nan)
    rows["sf"]["false_flag"] = float(pd.concat(healthy_cells).mean()) if healthy_cells else np.nan
    return rows


def main(seeds=3, out_dir="results"):
    models = load_or_train()
    os.makedirs(out_dir, exist_ok=True)
    table = []
    for scen, faults in SCENARIOS.items():
        agg = []
        for sd in range(seeds):
            agg.append(summarise(run(models, faults, 100 + sd), faults))
        def avg(sys, key):
            vals = [a[sys].get(key, np.nan) for a in agg]
            return float(np.nanmean(vals)) if not all(np.isnan(vals)) else np.nan
        table.append({
            "scenario": scen,
            "naive_acc": avg("naive", "acc_fault" if faults else "acc_overall"),
            "hold_last_acc": avg("hold", "acc_fault" if faults else "acc_overall"),
            "sensefusion_acc": avg("sf", "acc_fault" if faults else "acc_overall"),
            "naive_ece": avg("naive", "ece"),
            "sensefusion_ece": avg("sf", "ece"),
            "naive_conf_when_wrong": avg("naive", "conf_when_wrong"),
            "sensefusion_conf_when_wrong": avg("sf", "conf_when_wrong"),
            "fault_detection": avg("sf", "fault_detect"),
            "false_flag_rate": avg("sf", "false_flag"),
        })
        print(f"  {scen:<28} naive={table[-1]['naive_acc']:.3f}  "
              f"hold={table[-1]['hold_last_acc']:.3f}  "
              f"sensefusion={table[-1]['sensefusion_acc']:.3f}  "
              f"detect={table[-1]['fault_detection']:.3f}  "
              f"false_flag={table[-1]['false_flag_rate']:.3f}")
    res = pd.DataFrame(table)
    res.to_csv(os.path.join(out_dir, "benchmark.csv"), index=False)
    with open(os.path.join(out_dir, "benchmark.md"), "w") as fh:
        fh.write(res.round(3).to_markdown(index=False))
    with open(os.path.join(out_dir, "benchmark.json"), "w") as fh:
        json.dump(table, fh, indent=2, default=float)
    print(f"\nSaved results to {out_dir}/benchmark.(csv|md|json)")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    main(args.seeds)
