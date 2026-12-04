"""Model training and the learned components.

* Cross-modal reconstructors: for every sensor and every subset of the
  other sensors, a RandomForest that predicts the missing sensor's
  features. Uncertainty = spread of the individual trees + held-out error.
* State classifier: RandomForest over all features.
* Temporal prior: state-transition matrix learned from the sequence
  (this is the "historical context").
* Baseline statistics for the health monitor.
"""
from __future__ import annotations

import itertools
import os
import time
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from .config import ALL_FEATURES, RANDOM_SEED, SENSORS, STATE_PROFILES, STATES
from .simulator import generate_dataset

DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models",
                                  "sensefusion.joblib")


def _subsets(items):
    for r in range(1, len(items) + 1):
        yield from itertools.combinations(items, r)


@dataclass
class Reconstructor:
    target: str
    inputs: tuple
    model: RandomForestRegressor
    val_rmse: np.ndarray            # held-out error per target feature

    def predict(self, x_inputs: np.ndarray):
        """Return (mean, std) arrays for the target sensor's features."""
        x = np.ascontiguousarray(x_inputs.reshape(1, -1), dtype=np.float32)
        # call the low-level tree predictor directly (skips sklearn input
        # validation; ~20x faster for single-row real-time inference)
        per_tree = np.stack([t.tree_.predict(x)[0, :, 0]
                             for t in self.model.estimators_])
        mean = per_tree.mean(axis=0)
        epistemic = per_tree.std(axis=0)
        std = np.sqrt(epistemic ** 2 + (0.5 * self.val_rmse) ** 2)
        return mean, std


@dataclass
class SenseFusionModels:
    reconstructors: dict = field(default_factory=dict)  # (target, inputs) -> Reconstructor
    classifier: RandomForestClassifier | None = None
    transition: np.ndarray | None = None                 # P(s_t | s_{t-1})
    feat_mean: dict = field(default_factory=dict)
    feat_std: dict = field(default_factory=dict)
    feat_diff_std: dict = field(default_factory=dict)
    state_means: np.ndarray | None = None                # (n_states, n_feats)
    state_stds: np.ndarray | None = None
    metrics: dict = field(default_factory=dict)

    # ---------- helpers ----------
    def reconstructor_for(self, target: str, available: list[str]):
        key = (target, tuple(s for s in SENSORS if s in available and s != target))
        return self.reconstructors.get(key)

    def classify(self, X: np.ndarray) -> np.ndarray:
        """Fast predict_proba (same result as sklearn's, without per-call
        validation overhead). Columns follow classifier.classes_."""
        X = np.ascontiguousarray(X, dtype=np.float32)
        total = np.zeros((X.shape[0], len(self.classifier.classes_)))
        for t in self.classifier.estimators_:
            p = t.tree_.predict(X)
            if p.ndim == 3:                      # older sklearn: (n, outputs, classes)
                p = p[:, 0, :]
            total += p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
        return total / len(self.classifier.estimators_)

    def history_estimate(self, sensor: str, belief: np.ndarray):
        """Expected features of a sensor given the current state belief
        (mixture of state-conditional Gaussians)."""
        idx = [ALL_FEATURES.index(f) for f in SENSORS[sensor]]
        mu = self.state_means[:, idx]
        sd = self.state_stds[:, idx]
        mean = belief @ mu
        var = belief @ (sd ** 2 + mu ** 2) - mean ** 2
        return mean, np.sqrt(np.maximum(var, 1e-9))


def train(n_steps: int = 12000, seed: int = RANDOM_SEED, n_trees: int = 40,
          verbose: bool = True) -> SenseFusionModels:
    t0 = time.time()
    df = generate_dataset(n_steps, seed)
    split = int(len(df) * 0.8)
    tr, va = df.iloc[:split], df.iloc[split:]
    m = SenseFusionModels()

    # --- baseline stats for health monitoring
    for f in ALL_FEATURES:
        m.feat_mean[f] = float(tr[f].mean())
        m.feat_std[f] = float(tr[f].std())
        d = tr[f].diff().dropna()
        # robust volatility estimate (median absolute deviation of diffs)
        m.feat_diff_std[f] = float(1.4826 * np.median(np.abs(d - d.median())) + 1e-6)

    m.state_means = np.array([STATE_PROFILES[s][0] for s in STATES])
    m.state_stds = np.array([STATE_PROFILES[s][1] for s in STATES])

    # --- temporal prior (transition matrix with Laplace smoothing)
    idx = tr["state"].map({s: i for i, s in enumerate(STATES)}).values
    T = np.ones((len(STATES), len(STATES)))
    for a, b in zip(idx[:-1], idx[1:]):
        T[a, b] += 1
    m.transition = T / T.sum(axis=1, keepdims=True)

    # --- state classifier
    m.classifier = RandomForestClassifier(n_estimators=n_trees * 2, max_depth=14,
                                          min_samples_leaf=2, n_jobs=-1,
                                          random_state=seed)
    m.classifier.fit(tr[ALL_FEATURES].values, tr["state"].values)
    m.metrics["classifier_val_acc"] = float(
        (m.classifier.predict(va[ALL_FEATURES].values) == va["state"].values).mean())
    if verbose:
        print(f"  state classifier   val acc = {m.metrics['classifier_val_acc']:.3f}")

    # --- cross-modal reconstructors
    for target in SENSORS:
        others = [s for s in SENSORS if s != target]
        y_cols = SENSORS[target]
        for inputs in _subsets(others):
            x_cols = [f for s in inputs for f in SENSORS[s]]
            rf = RandomForestRegressor(n_estimators=n_trees, max_depth=12,
                                       min_samples_leaf=3, n_jobs=-1,
                                       random_state=seed)
            rf.fit(tr[x_cols].values, tr[y_cols].values)
            pred = rf.predict(va[x_cols].values).reshape(len(va), -1)
            rmse = np.sqrt(((pred - va[y_cols].values) ** 2).mean(axis=0))
            nrmse = float(np.mean(rmse / np.array([m.feat_std[c] for c in y_cols])))
            m.reconstructors[(target, inputs)] = Reconstructor(target, inputs, rf, rmse)
            m.metrics[f"recon_{target}<-{'+'.join(inputs)}_nrmse"] = nrmse
            if verbose:
                print(f"  reconstruct {target:<10} from {'+'.join(inputs):<22} "
                      f"normalised RMSE = {nrmse:.3f}")

    # single-threaded inference: joblib overhead dominates for 1-row batches
    m.classifier.n_jobs = 1
    for r in m.reconstructors.values():
        r.model.n_jobs = 1
    m.metrics["train_seconds"] = round(time.time() - t0, 1)
    if verbose:
        print(f"  trained in {m.metrics['train_seconds']} s")
    return m


def save(m: SenseFusionModels, path: str = DEFAULT_MODEL_PATH) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    joblib.dump(m, path, compress=3)
    return path


def load_or_train(path: str = DEFAULT_MODEL_PATH, verbose: bool = True) -> SenseFusionModels:
    if os.path.exists(path):
        try:
            return joblib.load(path)
        except Exception as exc:  # stale / incompatible pickle
            if verbose:
                print(f"Could not load models ({exc}); retraining.")
    m = train(verbose=verbose)
    save(m, path)
    return m
