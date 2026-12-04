"""SenseFusion live dashboard (Streamlit).

Run:  streamlit run app.py
"""
from __future__ import annotations

import json
import os
from collections import deque

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from sensefusion import FaultInjector, SenseFusionEngine, World, load_or_train
from sensefusion.config import SENSORS, STATE_ALERTS, STATES, UNITS

st.set_page_config(page_title="SenseFusion", page_icon="🛰️", layout="wide")

# ----------------------------------------------------------------- palette
# Dark-mode steps of the validated categorical palette + fixed status colours
C_OBS = "#338ced"        # observed  (slot 1, blue)
C_INF = "#e76624"        # inferred  (slot 2, orange)
C_AUX = "#00a888"        # 3rd series (slot 3, aqua)
GOOD, WARN, SERIOUS, CRIT = "#0aac23", "#fbb315", "#f18a59", "#dc3c3d"
TEXT, TEXT2, GRID, SURF = "#efefef", "#9c9c9c", "#2c2c2c", "#191919"

STATUS_STYLE = {   # status -> (icon, colour)  — never colour alone
    "OK": ("✅", GOOD), "RECOVERING": ("🔄", WARN), "NOISY": ("⚠️", SERIOUS),
    "INCONSISTENT": ("❓", SERIOUS), "FROZEN": ("🧊", CRIT), "MISSING": ("⛔", CRIT),
}
TAG_STYLE = {"OBSERVED": ("👁️ OBSERVED", GOOD), "DEGRADED": ("🌗 DEGRADED", WARN),
             "INFERRED": ("🤖 AI-INFERRED", C_INF)}
LEVEL_COLOUR = {"info": C_OBS, "warn": WARN, "danger": CRIT}
MODE_LABELS = {"ok": "✅ Healthy", "dropout": "⛔ Dropout (disconnected)",
               "noise": "⚠️ Heavy noise", "freeze": "🧊 Frozen (stuck value)",
               "drift": "📈 Drifting (miscalibrated)"}
SENSOR_ICON = {"camera": "📷", "microphone": "🎙️", "vibration": "📳"}

# Scripted demo: (step, sensor, mode)
DEMO_SCRIPT = [(40, "camera", "dropout"), (110, "microphone", "noise"),
               (170, "microphone", "ok"), (200, "vibration", "freeze"),
               (260, "camera", "ok"), (300, "vibration", "ok"),
               (340, "camera", "dropout"), (340, "microphone", "dropout"),
               (420, "camera", "ok"), (420, "microphone", "ok")]

st.markdown(f"""
<style>
.block-container {{padding-top: 3rem; max-width: 1400px;}}
.alert-card {{border-radius: 14px; padding: 18px 22px; border: 1px solid {GRID};
  background: #202020; display:flex; gap:18px; align-items:center;}}
.alert-icon {{font-size: 52px; line-height: 1;}}
.alert-text {{font-size: 26px; font-weight: 700; color: {TEXT};}}
.alert-sub {{color: {TEXT2}; font-size: 14px; margin-top: 4px;}}
.sensor-card {{border-radius: 12px; padding: 12px 14px; border: 1px solid {GRID};
  background: #202020; height: 100%;}}
.sensor-title {{font-weight: 700; font-size: 17px; color: {TEXT};}}
.pill {{display:inline-block; padding: 2px 9px; border-radius: 999px; font-size: 12px;
  font-weight: 600; margin: 4px 4px 0 0; color: {TEXT}; border: 1px solid;}}
.bar {{height: 6px; border-radius: 3px; background: {GRID}; margin-top: 8px;}}
.bar > div {{height: 6px; border-radius: 3px;}}
.small {{color: {TEXT2}; font-size: 12.5px; margin-top: 6px;}}
</style>""", unsafe_allow_html=True)


# ----------------------------------------------------------------- state
@st.cache_resource(show_spinner="Training SenseFusion models (first launch only, ~5 s)…")
def get_models():
    return load_or_train(verbose=False)


def reset(seed: int = 7):
    st.session_state.world = World(seed)
    st.session_state.injector = FaultInjector(seed + 1)
    st.session_state.engine = SenseFusionEngine(get_models(), seed=seed)
    st.session_state.history = deque(maxlen=400)
    st.session_state.last = None
    set_all_modes("ok")


def set_all_modes(mode: str):
    for s in SENSORS:
        st.session_state[f"mode_{s}"] = mode
    st.session_state._sync = True       # push into the widgets on next full run


models = get_models()
if "engine" not in st.session_state:
    reset()
# widget values may only be written before the widgets are created
for _s in SENSORS:
    if f"w_mode_{_s}" not in st.session_state or st.session_state.get("_sync"):
        st.session_state[f"w_mode_{_s}"] = st.session_state[f"mode_{_s}"]
st.session_state._sync = False


def advance(n: int):
    ss = st.session_state
    for _ in range(n):
        t_next = ss.engine.t + 1
        if ss.get("demo_on"):
            for (t, s, mode) in DEMO_SCRIPT:
                if t == t_next % 480:            # demo loops every 480 steps
                    ss[f"mode_{s}"] = mode
        for s in SENSORS:
            if ss.injector.modes[s] != ss[f"mode_{s}"]:
                ss.injector.set_mode(s, ss[f"mode_{s}"])
        truth, clean = ss.world.step()
        reading = ss.injector.apply(clean)
        out = ss.engine.step(reading)
        rec = {"t": out["t"], "truth": truth, "pred": out["state"],
               "conf": out["confidence"], "unc": out["uncertainty"]}
        for s, so in out["sensors"].items():
            rec[f"tag_{s}"] = so["tag"]
            rec[f"trust_{s}"] = so["trust"]
            for f, fo in so["features"].items():
                rec[f"raw_{f}"] = np.nan if fo["raw"] is None else fo["raw"]
                rec[f"clean_{f}"] = clean[f]
                rec[f"val_{f}"] = fo["value"]
                rec[f"sd_{f}"] = fo["uncertainty"]
        ss.history.append(rec)
        ss.last = out


# ----------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## 🛰️ SenseFusion")
    st.caption("Missing-sensor intelligence for an assistive awareness system "
               "(deaf / hard-of-hearing user).")
    running = st.toggle("▶ Live simulation", value=True)
    speed = st.slider("Steps per tick", 1, 5, 1)
    st.toggle("🎬 Auto demo script", key="demo_on",
              help="Automatically breaks and restores sensors to show every capability.")
    st.markdown("### Break a sensor")
    st.caption("Takes effect on the next step. The sensor cards always show the live state.")
    for s in SENSORS:
        st.selectbox(f"{SENSOR_ICON[s]} {s.title()}", list(MODE_LABELS),
                     format_func=MODE_LABELS.get, key=f"w_mode_{s}",
                     on_change=lambda s=s: st.session_state.__setitem__(
                         f"mode_{s}", st.session_state[f"w_mode_{s}"]))
    c1, c2 = st.columns(2)
    if c1.button("Restore all", use_container_width=True):
        set_all_modes("ok")
        st.rerun()
    if c2.button("Reset", use_container_width=True):
        reset()
        st.rerun()
    st.markdown("### Charts")
    chart_feat = {s: st.selectbox(f"{s.title()} feature", SENSORS[s], key=f"feat_{s}")
                  for s in SENSORS}
    show_truth = st.checkbox("Show hidden ground truth (simulator only)", value=False,
                             help="Ground truth is never visible to the AI; showing it "
                                  "lets judges see how good the reconstruction is.")


# ----------------------------------------------------------------- charts
def sensor_chart(df: pd.DataFrame, s: str, f: str):
    inferred = df[f"tag_{s}"] != "OBSERVED"
    fig = go.Figure()
    # shade periods where the sensor was not trusted
    runs, start = [], None
    for t, flag in zip(df.t, inferred):
        if flag and start is None:
            start = t
        if not flag and start is not None:
            runs.append((start, t)); start = None
    if start is not None:
        runs.append((start, df.t.iloc[-1]))
    for a, b in runs:
        fig.add_vrect(x0=a - 0.5, x1=b + 0.5, fillcolor=C_INF, opacity=0.08,
                      line_width=0, layer="below")

    est = df[f"val_{f}"].where(inferred)
    sd = df[f"sd_{f}"].where(inferred)
    fig.add_trace(go.Scatter(x=df.t, y=est + 2 * sd, line=dict(width=0),
                             hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=df.t, y=est - 2 * sd, line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(231,102,36,0.22)", name="95% uncertainty",
                             hoverinfo="skip"))
    if show_truth:
        fig.add_trace(go.Scatter(x=df.t, y=df[f"clean_{f}"], name="Hidden truth",
                                 line=dict(color=TEXT2, width=1, dash="dot")))
    fig.add_trace(go.Scatter(x=df.t, y=df[f"raw_{f}"], name="Sensor reading",
                             line=dict(color=C_OBS, width=2),
                             hovertemplate="t=%{x}<br>raw=%{y:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=df.t, y=est, name="AI-inferred",
                             line=dict(color=C_INF, width=2, dash="dash"),
                             hovertemplate="t=%{x}<br>inferred=%{y:.2f}<extra></extra>"))
    fig.update_layout(
        height=230, margin=dict(l=8, r=8, t=30, b=8), hovermode="x unified",
        title=dict(text=f"{SENSOR_ICON[s]} {s} · {f} ({UNITS[f]})",
                   font=dict(size=14, color=TEXT), x=0.01),
        paper_bgcolor=SURF, plot_bgcolor=SURF, font=dict(color=TEXT2, size=11),
        legend=dict(orientation="h", y=-0.18, x=0, font=dict(size=11)),
        xaxis=dict(gridcolor=GRID, zeroline=False, title=None),
        yaxis=dict(gridcolor=GRID, zeroline=False))
    return fig


def prob_chart(probs: dict):
    labels = [f"{STATE_ALERTS[s][0]} {s.replace('_', ' ')}" for s in STATES]
    vals = [probs[s] for s in STATES]
    fig = go.Figure(go.Bar(x=vals, y=labels, orientation="h", marker_color=C_OBS,
                           marker_line_width=0, text=[f"{v:.0%}" for v in vals],
                           textposition="outside", textfont=dict(color=TEXT2),
                           hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
    fig.update_layout(height=250, margin=dict(l=8, r=30, t=30, b=8),
                      title=dict(text="State belief (after fusion + history)",
                                 font=dict(size=14, color=TEXT), x=0.01),
                      paper_bgcolor=SURF, plot_bgcolor=SURF, font=dict(color=TEXT2),
                      xaxis=dict(range=[0, 1.25], gridcolor=GRID, tickformat=".0%"),
                      yaxis=dict(autorange="reversed"))
    return fig


def confidence_chart(df):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.t, y=df.conf, name="Confidence",
                             line=dict(color=C_OBS, width=2)))
    fig.add_trace(go.Scatter(x=df.t, y=df.unc, name="Uncertainty (entropy)",
                             line=dict(color=C_INF, width=2, dash="dash")))
    fig.update_layout(height=250, margin=dict(l=8, r=8, t=30, b=8), hovermode="x unified",
                      title=dict(text="Decision confidence vs uncertainty",
                                 font=dict(size=14, color=TEXT), x=0.01),
                      paper_bgcolor=SURF, plot_bgcolor=SURF, font=dict(color=TEXT2),
                      legend=dict(orientation="h", y=-0.2, x=0),
                      xaxis=dict(gridcolor=GRID), yaxis=dict(gridcolor=GRID, range=[0, 1.05]))
    return fig


# ----------------------------------------------------------------- live view
tab_live, tab_bench, tab_how = st.tabs(["🔴 Live system", "📊 Benchmark", "🧠 How it works"])

with tab_live:
    @st.fragment(run_every=0.6 if running else None)
    def live():
        ss = st.session_state
        if running or ss.last is None:
            advance(speed if ss.last is not None else 30)
        out = ss.last
        df = pd.DataFrame(ss.history)

        a = out["alert"]
        col = LEVEL_COLOUR[a["level"]]
        basis_icon = "👁️" if a["basis"] == "observed" else "🤖"
        st.markdown(f"""
        <div class="alert-card" style="border-left: 6px solid {col}">
          <div class="alert-icon">{a['icon']}</div>
          <div><div class="alert-text">{a['text']}</div>
          <div class="alert-sub">Confidence <b>{out['confidence']:.0%}</b> ·
          uncertainty {out['uncertainty']:.2f} · {basis_icon} based on <b>{a['basis']}</b>
          data · step {out['t']}</div></div>
        </div>""", unsafe_allow_html=True)

        st.write("")
        cols = st.columns(3)
        for c, (s, so) in zip(cols, out["sensors"].items()):
            icon, scol = STATUS_STYLE.get(so["status"], ("•", TEXT2))
            tlabel, tcol = TAG_STYLE[so["tag"]]
            trust = so["trust"]
            bar_col = GOOD if trust >= 0.85 else (WARN if trust >= 0.3 else CRIT)
            c.markdown(f"""
            <div class="sensor-card">
              <div class="sensor-title">{SENSOR_ICON[s]} {s.title()}</div>
              <span class="pill" style="border-color:{scol}">{icon} {so['status']}</span>
              <span class="pill" style="border-color:{tcol}">{tlabel}</span>
              <div class="bar"><div style="width:{trust*100:.0f}%; background:{bar_col}"></div></div>
              <div class="small">Trust {trust:.0%} · reliability {so['reliability']:.0%}
              {'· offline ' + str(so['outage_steps']) + ' steps' if so['outage_steps'] else ''}</div>
              <div class="small">{so['reason']}</div>
            </div>""", unsafe_allow_html=True)

        st.write("")
        win = df.tail(160)
        c1, c2, c3 = st.columns(3)
        for c, s in zip((c1, c2, c3), SENSORS):
            c.plotly_chart(sensor_chart(win, s, chart_feat[s]), use_container_width=True,
                           key=f"chart_{s}", config={"displayModeBar": False})

        c1, c2, c3 = st.columns([1.1, 1.1, 1])
        c1.plotly_chart(prob_chart(out["probabilities"]), use_container_width=True,
                        key="probs", config={"displayModeBar": False})
        c2.plotly_chart(confidence_chart(win), use_container_width=True, key="conf",
                        config={"displayModeBar": False})
        with c3:
            recent = df.tail(100)
            acc = float((recent.pred == recent.truth).mean())
            st.metric("Accuracy (last 100 steps, vs hidden truth)", f"{acc:.0%}")
            inferred_share = float(np.mean([(recent[f"tag_{s}"] != "OBSERVED").mean()
                                            for s in SENSORS]))
            st.metric("Share of sensor data AI-inferred", f"{inferred_share:.0%}")
            if show_truth:
                st.caption(f"Hidden truth now: **{df.truth.iloc[-1]}**")

        st.markdown("##### 📝 Event log (failures, recoveries, recalibration)")
        ev = list(ss.engine.events)[:8]
        if ev:
            st.dataframe(pd.DataFrame([{"step": e.t, "sensor": e.sensor, "event": e.kind,
                                        "details": e.message} for e in ev]),
                         hide_index=True, use_container_width=True)
        else:
            st.caption("No events yet — break a sensor in the sidebar.")

        with st.expander("🔎 Machine-readable output of this step (every value tagged)"):
            st.code(json.dumps(out, indent=2), language="json")

    live()

# ----------------------------------------------------------------- benchmark
with tab_bench:
    st.markdown("### Robustness benchmark")
    st.caption("150 healthy steps → 300 steps with the fault → 150 healthy steps, averaged "
               "over seeds. Accuracy is measured during the fault window.")
    path = os.path.join("results", "benchmark.csv")
    if st.button("Run benchmark now (≈1 min)"):
        import evaluate
        with st.spinner("Running scenarios…"):
            evaluate.main(seeds=1)
    if os.path.exists(path):
        res = pd.read_csv(path)
        fig = go.Figure()
        for col, name, colr in [("naive_acc", "Naive (mean-fill)", C_INF),
                                ("hold_last_acc", "Hold last value", C_AUX),
                                ("sensefusion_acc", "SenseFusion", C_OBS)]:
            fig.add_trace(go.Bar(x=res.scenario.str.replace("_", " "), y=res[col], name=name,
                                 marker_color=colr, marker_line_color=SURF, marker_line_width=2,
                                 hovertemplate="%{x}<br>" + name + ": %{y:.1%}<extra></extra>"))
        fig.update_layout(barmode="group", height=380, paper_bgcolor=SURF, plot_bgcolor=SURF,
                          font=dict(color=TEXT2), margin=dict(l=8, r=8, t=70, b=8),
                          title=dict(text="Accuracy under sensor failure", font=dict(color=TEXT)),
                          yaxis=dict(tickformat=".0%", gridcolor=GRID, range=[0, 1.05]),
                          legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.dataframe(res.round(3), hide_index=True, use_container_width=True)
        st.caption("ECE = expected calibration error (lower = confidence is more honest). "
                   "fault_detection = share of fault steps where the broken sensor was NOT "
                   "presented as observed. false_flag_rate = healthy-sensor steps wrongly "
                   "marked as not observed.")
    else:
        st.info("No results yet — click the button above or run `python evaluate.py`.")

# ----------------------------------------------------------------- explainer
with tab_how:
    st.markdown("""
### Pipeline
```
 camera ─┐
 mic    ─┼─► Health Monitor ─► Recalibrator ─► Reconstructor ─► Fusion ─► Tagged output ─► Alert
 vibr.  ─┘   missing/frozen/    warm-up trust,   cross-modal RF   Monte-Carlo   OBSERVED /
             noisy/inconsistent bias & σ update  + history prior  + Bayesian    DEGRADED /
             → reliability 0-1  after recovery   (precision-wtd)  temporal prior INFERRED
```
| Requirement | How SenseFusion does it |
|---|---|
| Detect missing / degraded modalities | Missing values, frozen-value detection, state-aware volatility test (noise), cross-modal consistency z-score (drift / miscalibration) |
| Estimate reliability of remaining modalities | Each sensor gets reliability ∈ [0,1]; only trusted sensors (≥0.6) are used to reconstruct others |
| Temporary representation of missing info | 9 Random-Forest reconstructors (every sensor from every subset of the others), fused with a historical estimate from the state belief |
| Quantify uncertainty | Tree-ensemble spread + held-out error → σ per feature; propagated by Monte-Carlo through the classifier; entropy of final belief |
| Never present inference as observation | Every value carries `source`: OBSERVED / DEGRADED / INFERRED, `inferred_from`, `method`, `uncertainty`; dashed lines + shaded bands in the UI |
| Recalibrate when the sensor returns | Compare last inference with first real reading → adapt uncertainty scale; trust warms up gradually; online bias correction while healthy |
""")
