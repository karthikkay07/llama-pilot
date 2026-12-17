"""Streamlit dashboard. Launch with ``llamapilot dashboard``."""

from __future__ import annotations

import argparse
import shutil
import sys

import pandas as pd
import streamlit as st

from llamapilot import __version__
from llamapilot.agent import AutonomyMonitor, explain_hardware_decision
from llamapilot.config import RUNNERS, load_settings
from llamapilot.controller import adjust_for_pressure, classify_failure, suggest_recovery
from llamapilot.hardware import BackendSwitcher, analyze_load, check_system_safety, select_hardware
from llamapilot.history import DecisionTrail, RunHistory
from llamapilot.objectives import (
    GOALS,
    MODES,
    PRIORITIES,
    classify_workload,
    get_weights,
    weights_for_goal,
    workload_to_mode,
)
from llamapilot.optimizers import bayesian_optimize
from llamapilot.predictor import PerformancePredictor
from llamapilot.runner import InferenceConfig, InferenceError, make_runner
from llamapilot.telemetry import SCENARIOS, apply_scenario, collect_telemetry, detect_hardware


def _cli_overrides() -> dict[str, str | None]:
    p = argparse.ArgumentParser(allow_abbrev=False, add_help=False)
    for flag in ("--config", "--runner", "--data-dir", "--llama-cli"):
        p.add_argument(flag)
    args, _ = p.parse_known_args(sys.argv[1:])
    return vars(args)


def _base_settings():
    opts = _cli_overrides()
    return load_settings(opts["config"]).with_overrides(
        runner=opts["runner"], data_dir=opts["data_dir"], llama_cli=opts["llama_cli"]
    )


def _state(key, factory):
    if key not in st.session_state:
        st.session_state[key] = factory()
    return st.session_state[key]


st.set_page_config(page_title="llamapilot", page_icon="🦙", layout="wide")
base = _base_settings()
switcher: BackendSwitcher = _state("switcher", BackendSwitcher)
autonomy: AutonomyMonitor = _state("autonomy", AutonomyMonitor)

# ------------------------------------------------------------------ sidebar
st.sidebar.title("🦙 llamapilot")
st.sidebar.caption(f"v{__version__} · telemetry-aware llama.cpp autotuner")

has_cli = shutil.which(base.llama_cli) is not None
default_runner = base.runner if (base.runner != "llama.cpp" or has_cli) else "simulated"
runner_name = st.sidebar.radio("Runner", RUNNERS, index=RUNNERS.index(default_runner), horizontal=True)
if runner_name == "llama.cpp" and not has_cli:
    st.sidebar.warning(f"`{base.llama_cli}` not found. Set LLAMAPILOT_LLAMA_CLI or use the simulator.")

model_keys = list(base.models)
if model_keys:
    model_label = st.sidebar.selectbox("Model", model_keys)
    model_path = base.models[model_label]
else:
    model_path = st.sidebar.text_input("Model path (.gguf)", value=base.default_model or "") or None
    model_label = model_path.rsplit("/", 1)[-1] if model_path else "default"

settings = base.with_overrides(runner=runner_name)
runner = make_runner(settings)

mode = st.sidebar.selectbox("Optimisation mode", MODES)
threads = st.sidebar.slider("Threads", 1, settings.max_threads, min(4, settings.max_threads))
batch = st.sidebar.slider("Batch size", 8, 512, 32, step=8)

st.sidebar.divider()
auto_optimize = st.sidebar.toggle("Auto-optimise before running")
n_trials = st.sidebar.slider("Bayesian trials", 5, 30, 15)
goal = st.sidebar.selectbox("Goal", GOALS)
priority = st.sidebar.selectbox("Priority", PRIORITIES)

st.sidebar.divider()
scenario = st.sidebar.selectbox(
    "Scenario simulation", SCENARIOS, help="Overlay synthetic load to demo adaptive behaviour."
)

history = RunHistory(settings.history_file)
trail = DecisionTrail(settings.decision_trail_file)

# --------------------------------------------------------------- decisions
st.title("GPU-aware LLM inference autopilot")

prompt = st.text_area("Prompt", placeholder=settings.prompt, height=90).strip() or settings.prompt
workload = classify_workload(prompt)
detected_mode = workload_to_mode(workload)

telemetry = apply_scenario(collect_telemetry(cpu_interval=0.2), scenario)
if scenario != "Normal":
    st.info(f"Scenario **{scenario}** active — telemetry below is partly simulated.")
hw = detect_hardware(telemetry)
decision = select_hardware(workload, telemetry, hw)
trail.record(workload, telemetry, decision)
live_backend, live_reason = switcher.evaluate(decision.choice, telemetry)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Workload", workload.replace("_", " "))
c2.metric("Strategy", detected_mode)
c3.metric("Routed to", live_backend.upper())
c4.metric("Safety", check_system_safety(telemetry))

left, right = st.columns([3, 2])
with left:
    st.subheader("Why this config?")
    for line in explain_hardware_decision(workload, telemetry, hw, decision):
        st.markdown(f"- {line}")
    st.caption(f"Live adaptation: {live_reason}")
    with st.expander("Decision factors"):
        load = analyze_load(telemetry)
        st.json({"scores": {"cpu": decision.cpu_score, "gpu": decision.gpu_score}, "load": load,
                 "cooldown_remaining_sec": round(switcher.cooldown.remaining(), 1)})  # fmt: skip
with right:
    st.subheader("System telemetry")
    gpu = telemetry.get("gpu")
    t1, t2, t3 = st.columns(3)
    t1.metric("CPU", f"{telemetry['cpu_percent']:.0f}%")
    t2.metric("RAM", f"{telemetry['ram_used_percent']:.0f}%")
    t3.metric("GPU", f"{gpu['gpu_util_percent']:.0f}%" if gpu else "n/a")

    current = InferenceConfig(threads, batch, model_path, live_backend)
    suggested, why = adjust_for_pressure(current, telemetry)
    if why:
        st.success(f"Suggest threads {threads}→{suggested.threads}, batch {batch}→{suggested.batch}")
        st.caption("; ".join(why))
    else:
        st.caption("Adaptive controller: current config suits the load.")

    df_hist = history.read()
    pred = PerformancePredictor().fit(df_hist).predict(threads, batch)
    if pred.tokens_per_sec is not None:
        st.caption(f"Predicted for this config: ~{pred.tokens_per_sec:.1f} tok/s, ~{pred.latency_sec:.1f}s")

reopt = autonomy.check(telemetry, hw)
if reopt:
    st.warning(reopt)

b1, b2 = st.columns(2)
run_clicked = b1.button("▶ Run inference", type="primary", width="stretch")
opt_clicked = b2.button("🔎 Run Bayesian optimiser", width="stretch")


def _weights():
    return weights_for_goal(goal, priority) if goal != "balanced" else get_weights(mode)


def _optimise(template: InferenceConfig):
    progress = st.progress(0.0, text="Optimising…")
    done = []

    def tick(trial):
        done.append(trial)
        progress.progress(len(done) / n_trials, text=f"Trial {len(done)}/{n_trials}: score {trial.score:.2f}")

    result = bayesian_optimize(runner, prompt, _weights(), template, n_trials=n_trials,
                               max_threads=settings.max_threads, on_trial=tick)  # fmt: skip
    progress.empty()
    trials_df = pd.DataFrame(
        [{"threads": t.config.threads, "batch": t.config.batch, "score": t.score,
          "tokens_per_sec": t.metrics["tokens_per_sec"], "latency_sec": t.metrics["latency_sec"]}
         for t in result.trials]
    )  # fmt: skip
    return result, trials_df


if opt_clicked:
    result, trials_df = _optimise(InferenceConfig(threads, batch, model_path, live_backend))
    st.subheader("Bayesian optimisation")
    st.success(
        f"Best: threads={result.best_config.threads}, batch={result.best_config.batch} "
        f"(score {result.best_score:.2f}, {result.best_metrics['tokens_per_sec']} tok/s)"
    )
    st.scatter_chart(trials_df, x="threads", y="batch", color="score", size="tokens_per_sec")
    st.dataframe(trials_df.sort_values("score", ascending=False), width="stretch")

if run_clicked:
    config = InferenceConfig(threads, batch, model_path, live_backend)
    if auto_optimize:
        result, _ = _optimise(config)
        config = result.best_config
        st.info(f"Auto-optimised → threads={config.threads}, batch={config.batch}")
    try:
        with st.spinner("Running inference…"):
            out = runner.run(prompt, config)
    except InferenceError as exc:
        plan = suggest_recovery(classify_failure(str(exc), telemetry), config)
        st.error(f"{exc}\n\n**Recovery:** {plan.message}")
        st.stop()

    after = collect_telemetry(cpu_interval=0.1)
    gpu_after = after.get("gpu") or {}
    history.append(
        {"model": model_label, "backend": config.backend, "threads": config.threads,
         "batch": config.batch, "latency_sec": out.latency_sec, "tokens_per_sec": out.tokens_per_sec,
         "ttft_sec": out.ttft_sec, "cpu_percent": after["cpu_percent"],
         "ram_used_percent": after["ram_used_percent"],
         "gpu_util_percent": gpu_after.get("gpu_util_percent"),
         "vram_used_mb": gpu_after.get("vram_used_mb"), "vram_total_mb": gpu_after.get("vram_total_mb")}
    )  # fmt: skip

    st.subheader("Result")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Latency", f"{out.latency_sec:.2f}s")
    m2.metric("Tokens/s", f"{out.tokens_per_sec}" if out.tokens_per_sec is not None else "n/a")
    m3.metric("TTFT", f"{out.ttft_sec}s" if out.ttft_sec is not None else "n/a")
    m4.metric("Backend", config.backend.upper())
    post, post_why = adjust_for_pressure(config, after, {"latency_sec": out.latency_sec})
    if post_why:
        st.info(f"Next time try threads={post.threads}, batch={post.batch} — " + "; ".join(post_why))
    st.text_area("Model output", out.output or "(no output)", height=200)

# ------------------------------------------------------------------ history
df = history.read()
if not df.empty:
    st.divider()
    st.subheader("Performance history")
    h1, h2 = st.columns(2)
    with h1:
        st.caption("Throughput and latency over runs")
        st.line_chart(df[["tokens_per_sec", "latency_sec"]])
    with h2:
        st.caption("Batch vs latency")
        st.scatter_chart(df, x="batch", y="latency_sec", color="backend")

    st.caption("CPU vs GPU (mean of logged runs)")
    summary = df.groupby("backend")[["tokens_per_sec", "latency_sec", "ttft_sec"]].mean().round(2)
    st.dataframe(summary, width="stretch")
    with st.expander("Raw history"):
        st.dataframe(df, width="stretch")
