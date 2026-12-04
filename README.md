# 🛰️ SenseFusion — AI for Missing-Sensor Intelligence

**Problem statement SNH-AI-04.** A multimodal AI system that keeps working when sensors fail. It *reasons about the missing information* instead of just reporting "sensor unavailable", and it **never presents a guess as an observation**.

**Use case:** an assistive awareness system for a **deaf / hard-of-hearing user**. A camera, a microphone and a vibration sensor watch the room, and the user sees visual alerts: *someone at the door, someone talking to you, alarm, someone walked in…* If the microphone dies at night, the fire alarm still has to be detected, and the user must know the alert is based on AI inference.

![SenseFusion dashboard: camera recovered, microphone noisy and AI-inferred](docs/dashboard.png)

---

## ✅ Requirement checklist

| Required capability | How SenseFusion does it | Where |
|---|---|---|
| **Detect missing or degraded modalities** | 4 detectors: missing data, frozen (stuck) values, **state-aware** volatility test (noise), and **cross-modal consistency** (drift / miscalibration, i.e. the sensor disagrees with every other sensor) | `sensefusion/health.py` |
| **Estimate reliability of remaining modalities** | Every sensor gets a reliability score from 0 to 1. Only trusted sensors (≥ 0.6) are used to rebuild others. Hysteresis stops flapping between states | `health.py`, `engine.py` |
| **Generate a temporary representation of missing info** | 9 Random-Forest reconstructors (every sensor from every subset of the others), **precision-weighted** with a *historical* estimate from the current state belief | `models.py`, `engine.py` |
| **Quantify uncertainty** | σ per feature = tree-ensemble disagreement + held-out error. Propagated by **Monte-Carlo sampling** through the classifier; final uncertainty = entropy of the belief | `engine.py` |
| **Never present inference as observation** | Every value carries `source: OBSERVED / DEGRADED / INFERRED`, `raw` (null if no data), `inferred_from`, `method`, `uncertainty`. The UI shows inferred values as dashed lines with shaded 95 % bands, and alerts say *"partly AI-inferred"* | `engine.py`, `app.py` |
| **Recalibrate when the sensor returns** | Compares the last inference with the first real reading and **adapts the uncertainty scale**. Trust **warms up gradually**. Online **bias correction** runs while the sensor is healthy | `engine.py` (`_on_recovery`) |
| **≥ 3 modalities, intentional failure, adaptive reconstruction, uncertainty visualisation** | Camera, microphone, vibration · 5 fault modes (dropout, noise, freeze, drift) · live dashboard | `simulator.py`, `app.py` |

---

## 🧱 Tech stack

| Layer | Technology | Why |
|---|---|---|
| Language | **Python 3.10+** | Standard for ML |
| ML | **scikit-learn** (RandomForest regressors + classifier), **NumPy** | Fast to train (≈ 3 s), gives uncertainty for free from tree disagreement, no GPU needed |
| Probabilistic reasoning | Bayesian temporal filter (learned transition matrix), Monte-Carlo uncertainty propagation | Uses history when sensors are unreliable; honest confidence |
| Data | Built-in sensor simulator with ground truth + fault injection (**pandas**) | Lets us *measure* how well reconstruction works |
| Dashboard | **Streamlit** + **Plotly** | Interactive live demo with no frontend code |
| API | **FastAPI** + Uvicorn | Plug real sensors / other apps in via REST |
| Tests | **pytest** (12 tests, one per requirement) | Proof the requirements are met |
| Deploy | Streamlit Community Cloud (free) · Docker (Render / Railway / Hugging Face Spaces) | One-click public demo link |

---

## 📁 Project structure

```
sensefusion/
├── app.py                  # Streamlit live dashboard  ← the demo
├── api.py                  # FastAPI REST service
├── train.py                # trains & saves all models (≈3 s)
├── evaluate.py             # robustness benchmark vs. baselines
├── sensefusion/
│   ├── config.py           # sensors, features, states, thresholds
│   ├── simulator.py        # world simulator + fault injector
│   ├── models.py           # reconstructors, classifier, temporal prior
│   ├── health.py           # fault detection + reliability scores
│   └── engine.py           # the full pipeline (fusion, tagging, recalibration)
├── tests/test_sensefusion.py
├── results/benchmark.*     # benchmark output (csv / md / json)
├── requirements.txt  Dockerfile  run.sh  run.bat
└── .streamlit/config.toml  # dark theme
```

### Pipeline

```
camera ─┐
mic    ─┼─► Health Monitor ─► Recalibrator ─► Reconstructor ─► Fusion ─► Tagged output ─► Alert for user
vibr.  ─┘   missing/frozen/    warm-up trust,   cross-modal RF   Monte-Carlo   OBSERVED /
            noisy/inconsistent bias & σ update  ⊕ history prior  × Bayesian    DEGRADED /
            → reliability 0–1  after recovery   (precision-wtd)  temporal prior INFERRED
```

---

## ▶️ How to run it (local)

### Prerequisites
- **Python 3.10, 3.11 or 3.12** ([python.org](https://www.python.org/downloads/)). On Windows, tick **"Add Python to PATH"** during install.
- Git (optional, for deployment)

### Quick start: one command
- **Windows:** double-click `run.bat`, or run it in a terminal
- **Mac / Linux:** `bash run.sh`

### Manual steps
```bash
cd sensefusion

# 1. create & activate a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # Mac / Linux

# 2. install dependencies
pip install -r requirements.txt

# 3. train the models (≈ 3–5 seconds)
python train.py

# 4. launch the dashboard → opens http://localhost:8501
streamlit run app.py
```

### Other commands
```bash
pytest -q                          # run the 12 requirement tests
python evaluate.py                 # benchmark → results/benchmark.md
uvicorn api:app --port 8000        # REST API → http://localhost:8000/docs
```

> If you skip `train.py`, the app trains automatically on first launch.

---

## 🎬 Demo script for the judges (≈ 2 minutes)

1. **Normal operation.** All three cards are green and show *OBSERVED*. The alert shows what's happening.
2. **Kill the camera.** Sidebar → Camera → *Dropout*. The card turns ⛔ MISSING / 🤖 AI-INFERRED, the chart switches to an **orange dashed line with an uncertainty band**, and the alert says *"partly AI-inferred (camera)"*. Accuracy stays high.
3. **Add noise to the microphone.** It is detected as ⚠️ NOISY and its trust drops. Now two sensors are reconstructed from vibration plus history.
4. **Tick "Show hidden ground truth".** This shows how close the AI's reconstruction is to reality, which the AI itself never sees.
5. **Restore all.** Watch the 🔄 RECOVERING status, then the event log: *"camera back online… last reconstruction error = 0.38 sd… uncertainty scale → 0.92… warming up trust"*. That is the recalibration step.
6. **Benchmark tab.** Show the bar chart: SenseFusion vs. naive approaches.
7. Open **"Machine-readable output"** to show that every value is tagged.

You can also turn on **🎬 Auto demo script** to break and restore sensors automatically.

---

## 📊 Results (`python evaluate.py`, 3 seeds, accuracy during the fault window)

| Scenario | Naive (mean-fill) | Hold last value | **SenseFusion** | Calibration error (ECE), naive → SF | Fault detected | Healthy sensor wrongly flagged |
|---|---|---|---|---|---|---|
| all healthy | 100% | 100% | **99%** | 0.011 → 0.006 | — | 1.8% |
| camera dropout | 98% | 89% | **98%** | 0.027 → 0.009 | 100% | 2.3% |
| microphone noise | 86% | 86% | **96%** | 0.037 → 0.012 | 93% | 2.4% |
| vibration frozen | 76% | 76% | **97%** | 0.094 → 0.012 | 98% | 2.1% |
| microphone drift | 25% | 25% | **91%** | 0.171 → 0.034 | 81% | 3.2% |
| camera + microphone dropout | 28% | 35% | **95%** | 0.192 → 0.015 | 100% | 2.6% |
| all sensors dropout | 2% | 32% | **70%** | 0.329 → 0.096 | 100% | 4.0% |

![Benchmark chart](docs/benchmark.png)

**Takeaways**
- With **two of three sensors dead**, accuracy goes from **28 % to 95 %**.
- Silent failures (frozen, drifting) are the dangerous ones because naive systems trust them. SenseFusion detects them and goes from **25 % to 91 %**.
- **Confidence is honest:** calibration error drops 3–13× in fault scenarios.
- **Honest limitation:** with *all* sensors dead there is no new evidence. The system falls back on history and base rates (70 %), and its uncertainty rises toward the maximum instead of pretending to know.

---

## 🔌 REST API example

```bash
# camera missing (fields omitted / null = sensor down)
curl -X POST localhost:8000/infer -H "Content-Type: application/json" \
     -d '{"sound_db":72,"pitch_hz":420,"vib_amp":0.75,"vib_freq":12}'
```
Response (abridged):
```json
{
  "state": "door_knock", "confidence": 0.98, "uncertainty": 0.08,
  "alert": {"text": "Someone is knocking at the door", "basis": "partly AI-inferred (camera)"},
  "sensors": {
    "camera": {"status": "MISSING", "tag": "INFERRED", "trust": 0.0,
      "features": {"motion": {"value": 0.21, "raw": null, "uncertainty": 0.07,
                  "source": "INFERRED", "inferred_from": ["microphone","vibration"],
                  "method": "cross-modal+history"}}},
    "microphone": {"status": "OK", "tag": "OBSERVED", "...": "..."}
  }
}
```
Also available: `GET /simulate?steps=200&camera=dropout&microphone=noise` and `POST /reset`. Interactive docs are at `/docs`.

---

## 🚀 Deployment

### Option A: Streamlit Community Cloud (free, easiest, recommended)
1. Create a GitHub account and a **new public repository**, e.g. `sensefusion`.
2. Push the project:
   ```bash
   git init
   git add .
   git commit -m "SenseFusion"
   git branch -M main
   git remote add origin https://github.com/<your-username>/sensefusion.git
   git push -u origin main
   ```
3. Go to **[share.streamlit.io](https://share.streamlit.io)** → sign in with GitHub → **Create app**.
4. Choose your repo, branch `main`, main file `app.py`. Under *Advanced settings*, pick Python 3.11 → **Deploy**.
5. After about 2 minutes you get a public link like `https://sensefusion.streamlit.app`. Put it in your submission.
   (Models are trained automatically on first launch; `models/*.joblib` is git-ignored on purpose.)

### Option B: Hugging Face Spaces (free, Docker)
1. Create a Space at [huggingface.co/new-space](https://huggingface.co/new-space) → SDK **Docker**.
2. Push this folder to the Space's git repo. In the Space settings, set the app port to `8501`, or add `app_port: 8501` to the Space README header.

### Option C: Render / Railway (Docker)
1. Push to GitHub → on [render.com](https://render.com): **New → Web Service** → connect the repo.
2. Render detects the `Dockerfile` automatically. The container reads `$PORT`, so no changes are needed.

### Run with Docker locally
```bash
docker build -t sensefusion .
docker run -p 8501:8501 sensefusion
```

---

## 🧠 Design decisions (good for Q&A)

- **Why Random Forests?** They train in seconds, need no GPU, and the disagreement between trees is a built-in **epistemic uncertainty** estimate. On structured sensor features they are strong.
- **Why a state-aware noise test?** An alarm is naturally more volatile than a quiet room. A fixed threshold flagged every loud event as noise (12 % false flags). Making "normal volatility" depend on the believed state cut that to about 2 %.
- **Why min-over-sources for consistency?** When the microphone is faulty, the vibration sensor looks inconsistent with it too. Checking each sensor against each trusted sensor *individually*, and taking the best agreement, pins the blame on the real culprit.
- **Why Monte-Carlo fusion?** Reconstructed values are distributions, not numbers. Sampling them through the classifier turns sensor-level uncertainty into decision-level uncertainty.
- **Why gradual trust warm-up?** A sensor that has just reconnected may still be unstable. Trust ramps over up to 10 steps, scaled by how long it was offline.

## 🔭 Future work
- Replace the simulator with real streams (phone camera, microphone, IMU from a headset or wearable) through the REST API
- Deep sequence models (temporal transformers) for reconstruction from longer history
- Raw-signal modalities (spectrograms, video frames) with learned embeddings
- Per-user adaptation of alert thresholds
