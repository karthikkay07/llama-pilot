import os
import pandas as pd
import streamlit as st
from runner import run_inference_stream
from profiler import get_system_info
from system_monitor import get_cpu_metrics, get_ram_metrics, get_gpu_metrics
from telemetry import collect_telemetry
from safety_guard import check_system_safety
from adaptive_controller import adjust_for_system_pressure
from metrics import build_metrics
from bayesian_optimiser import run_bayesian_optimization
from workload_classifier import classify_workload
from workload_strategy import map_workload_to_mode
from reasoning import generate_reasoning
from hardware_detector import detect_hardware
from hardware_selector import select_hardware
from backend_router import route_backend
from decision_trail import log_decision_trail
from prompt_config import get_prompt, set_prompt_for_run
from reasoning_engine import explain_decision
from autonomy_controller import should_reoptimize
from recovery_manager import suggest_recovery, classify_failure
from predictor import get_predictor
from logger import log_run, LOG_FILE, read_history_csv
from gpu_affinity import estimate_gpu_affinity, gpu_idle_factor, vram_pressure

# ---------------- UI CONFIG ----------------
st.set_page_config(page_title="LLM Optimizer Dashboard", layout="wide")

st.title("GPU-Aware LLM Performance Optimizer (CPU Mode)")

# ---------------- SIDEBAR ----------------
st.sidebar.header("Inference Settings")

model_choice = st.sidebar.selectbox(
    "Select Model",
    ["Q4_K_M", "Q8_0"]
)

mode = st.sidebar.selectbox(
    "Optimization Mode",
    ["balanced", "latency", "throughput", "memory"]
)

threads = st.sidebar.slider("Threads", 1, 12, 10)
batch = st.sidebar.slider("Batch Size", 8, 512, 32)
n_trials = st.sidebar.slider("Bayesian Trials", 5, 30, 15)
auto_optimize = st.sidebar.checkbox("Enable Auto-Optimization")
goal_spec = {
    "goal": st.sidebar.selectbox("Goal", ["balanced", "minimize_latency", "maximize_throughput", "minimize_ram"]),
    "priority": st.sidebar.selectbox("Priority", ["medium", "high", "low"]),
}

scenario = st.sidebar.selectbox(
    "Scenario Simulation Mode",
    ["Normal", "Simulate Production Load", "Simulate GPU Contention", "Simulate Low RAM"],
    help="For demos: simulate high load, GPU contention, or low RAM to see adaptive behaviour.",
)


def apply_scenario_to_telemetry(telemetry, scenario_name):
    """Strong overrides for demos: scenarios should be visually obvious."""
    t = telemetry.copy()

    if scenario_name == "Simulate Production Load":
        t["cpu_percent"] = max(t["cpu_percent"], 92)
        t["ram_used_percent"] = max(t["ram_used_percent"], 88)
    elif scenario_name == "Simulate GPU Contention" and t.get("gpu"):
        gpu = dict(t["gpu"])
        gpu["gpu_util_percent"] = max(gpu.get("gpu_util_percent") or 0, 95)
        t["gpu"] = gpu
    elif scenario_name == "Simulate Low RAM":
        t["ram_used_percent"] = max(t["ram_used_percent"], 94)

    return t

# ---------------- MODEL PATH ----------------
MODEL_PATHS = {
    "Q4_K_M": r"C:\Users\karth\llama.cpp\models\tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
    "Q8_0": r"C:\Users\karth\llama.cpp\models\tinyllama-1.1b-chat-v1.0.Q8_0.gguf"
}

model_path = MODEL_PATHS[model_choice]

# ---------------- MAIN PANEL ----------------
prompt = st.text_area(
    "Prompt to test (enter any text)",
    value="",
    placeholder="e.g. Explain GPUs simply., or write your own question...",
    height=100,
)
if not (prompt or "").strip():
    prompt = get_prompt()
set_prompt_for_run(prompt)

workload = classify_workload(prompt)
detected_mode = map_workload_to_mode(workload)
st.info(f"Workload Type: {workload}")
st.info(f"Optimization Strategy: {detected_mode}")

telemetry = collect_telemetry()
telemetry = apply_scenario_to_telemetry(telemetry, scenario)
if scenario != "Normal":
    st.info("Demo mode: **{}** – telemetry is simulated so you can see safety and adaptive behaviour without real load.".format(scenario))
hw = detect_hardware(telemetry)
hardware_choice, reason, gpu_score, cpu_score = select_hardware(workload, telemetry, hw)
log_decision_trail(workload, telemetry, gpu_score, cpu_score, hardware_choice, reason)
backend = route_backend(hardware_choice)

st.subheader("Hardware Decision")
st.success("Selected: **{}** (backend: {})".format(hardware_choice.upper(), backend))
st.write("**Reason:**", reason)
if gpu_score is not None:
    st.caption("GPU score: {:.2f}  |  CPU score: {:.2f}".format(gpu_score, cpu_score))

st.subheader("Why GPU vs CPU? (Feature importance)")
st.caption("Research-level explainability: how the decision is computed from workload and telemetry.")
cpu_idle = max(0, 1 - telemetry.get("cpu_percent", 0) / 100)
cpu_bias = 0.8 if workload == "latency_sensitive" else 0.4
cpu_score_expl = 0.6 * cpu_idle + 0.4 * cpu_bias

if hw.get("gpu_available"):
    affinity = estimate_gpu_affinity(workload)
    idle_factor = gpu_idle_factor(hw.get("gpu_util"))
    vram_p = vram_pressure(hw.get("vram_used") or 0, hw.get("vram_total") or 1)
    gpu_score_expl = max(0, min(1, 0.5 * affinity + 0.3 * idle_factor - 0.2 * vram_p))
else:
    affinity = None
    idle_factor = None
    vram_p = None
    gpu_score_expl = None

# All string values so Streamlit/Arrow can serialize the table
def _sv(x):
    return "-" if x is None else str(round(x, 2)) if isinstance(x, (int, float)) else str(x)

explain_rows = [
    {"Feature": "CPU idle", "Weight": "0.6", "CPU value": _sv(cpu_idle), "GPU value": "-"},
    {"Feature": "Latency bias", "Weight": "0.4", "CPU value": _sv(cpu_bias), "GPU value": "-"},
    {"Feature": "GPU affinity", "Weight": "0.5", "CPU value": "-", "GPU value": _sv(affinity)},
    {"Feature": "GPU idle factor", "Weight": "0.3", "CPU value": "-", "GPU value": _sv(idle_factor)},
    {"Feature": "VRAM pressure", "Weight": "-0.2", "CPU value": "-", "GPU value": _sv(vram_p)},
]
st.dataframe(pd.DataFrame(explain_rows), use_container_width=True, height=220)
if gpu_score_expl is not None:
    winner = "GPU" if gpu_score_expl > cpu_score_expl else "CPU"
    st.success("**Decision:** {} chosen (CPU = {:.2f}, GPU = {:.2f}). {}".format(
        winner, cpu_score_expl, gpu_score_expl, reason))
else:
    st.success("**Decision:** CPU selected (score = {:.2f}). No GPU available.".format(cpu_score_expl))

st.subheader("Why this config?")
why_text = explain_decision(workload, telemetry, hw, hardware_choice)
st.text_area("Decision reasoning", why_text, height=120, disabled=True, key="why_config")

reopt, reopt_msg = should_reoptimize(telemetry, hw, None)
if reopt and reopt_msg:
    st.warning(reopt_msg)

st.subheader("Why this config?")
why_text = explain_decision(workload, telemetry, hw, hardware_choice)
st.text_area("Decision reasoning", why_text, height=120, disabled=True, key="why_config")

reopt, reopt_msg = should_reoptimize(telemetry, hw, None)
if reopt and reopt_msg:
    st.warning(reopt_msg)

st.subheader("Why this config?")
why_text = explain_decision(workload, telemetry, hw, hardware_choice)
st.text_area("Decision reasoning", why_text, height=120, disabled=True, key="why_config")

reopt, reopt_msg = should_reoptimize(telemetry, hw, None)
if reopt and reopt_msg:
    st.warning(reopt_msg)

col_btn1, col_btn2 = st.columns(2)
run_button = col_btn1.button("Run Inference")
bayesian_button = col_btn2.button("Run Bayesian Optimiser")

# ---------------- SYSTEM TELEMETRY ----------------
st.subheader("System Telemetry")

cpu = get_cpu_metrics()
ram = get_ram_metrics()
gpu = get_gpu_metrics()

col1, col2, col3 = st.columns(3)
col1.metric("CPU Usage %", cpu["cpu_percent"])
col2.metric("RAM Usage %", ram["ram_used_percent"])
if gpu:
    col3.metric("GPU Usage %", gpu["gpu_util_percent"])
else:
    col3.metric("GPU", "Not Available")

# ---------------- LIVE SYSTEM PRESSURE ----------------
st.subheader("System Pressure")

safety_status = check_system_safety(telemetry)

p1, p2, p3 = st.columns(3)
p1.metric("CPU Load", f"{telemetry['cpu_percent']}%")
p2.metric("RAM Pressure", f"{telemetry['ram_used_percent']}%")
p3.metric("Safety Status", safety_status)

pred = get_predictor().predict(threads, batch)
if pred.get("expected_latency") is not None or pred.get("expected_throughput") is not None:
    st.caption("Predicted (current config): latency ~{} s, throughput ~{} t/s".format(
        f"{pred['expected_latency']:.1f}" if pred.get("expected_latency") is not None else "-",
        f"{pred['expected_throughput']:.1f}" if pred.get("expected_throughput") is not None else "-",
    ))

current_cfg = {"threads": threads, "batch": batch, "model_path": model_path}
adjusted = adjust_for_system_pressure(current_cfg, telemetry)

st.subheader("Adaptive Batch Size Controller")
st.caption("Real-time tuning: increase batch when GPU idle, reduce when latency spikes or system under pressure.")
if adjusted["threads"] != threads or adjusted["batch"] != batch:
    st.success(
        "**Suggested change:** threads {} → {}, batch {} → {} (based on current load).".format(
            threads, adjusted["threads"], batch, adjusted["batch"]
        )
    )
else:
    st.info("Current config is suitable; no change suggested.")

# ---------------- PERFORMANCE HISTORY & CONFIG COMPARISON ----------------
if os.path.exists(LOG_FILE):
    df = read_history_csv()
    if not df.empty:
        st.subheader("Hardware Saturation Visualiser")
        st.caption("How GPU scales vs CPU: saturation and batch vs latency. Run a few inferences to populate curves.")
        vis_cols = st.columns(2)
        if "cpu_percent" in df.columns:
            with vis_cols[0]:
                st.write("**CPU saturation** (over runs)")
                st.line_chart(df[["cpu_percent"]], height=220)
        else:
            with vis_cols[0]:
                st.write("**CPU saturation**")
                st.caption("Run inference with the app to log CPU%; curve appears here.")

        if "gpu_util_percent" in df.columns:
            with vis_cols[1]:
                st.write("**GPU saturation** (over runs)")
                st.line_chart(df[["gpu_util_percent"]], height=220)
        else:
            with vis_cols[1]:
                st.write("**GPU saturation**")
                st.caption("Log GPU runs to see GPU utilisation over time.")

        if "batch" in df.columns and "latency_sec" in df.columns:
            st.subheader("Batch vs Latency")
            st.caption("Trade-off: larger batch can increase throughput but may increase latency.")
            st.scatter_chart(
                df[["batch", "latency_sec"]].rename(
                    columns={"batch": "Batch", "latency_sec": "Latency (sec)"}
                )
            )

        st.subheader("Performance History")
        if "tokens_per_sec" in df.columns and "latency_sec" in df.columns:
            st.line_chart(df[["tokens_per_sec", "latency_sec"]])

        st.subheader("Config Comparison")
        cols = [c for c in ["threads", "batch", "tokens_per_sec", "latency_sec"] if c in df.columns]
        if cols:
            st.dataframe(df[cols])

        st.subheader("Comparison: CPU vs GPU")
        st.caption("Side-by-side: makes the USP visual. Run on both backends to fill both columns.")
        has_backend = "backend" in df.columns
        cpu_df = df[df["backend"] == "cpu"] if has_backend else df
        gpu_df = df[df["backend"] == "gpu"] if has_backend else pd.DataFrame()
        cpu_tps = cpu_df["tokens_per_sec"].mean() if "tokens_per_sec" in cpu_df.columns and not cpu_df.empty else None
        cpu_lat = cpu_df["latency_sec"].mean() if "latency_sec" in cpu_df.columns and not cpu_df.empty else None
        gpu_tps = gpu_df["tokens_per_sec"].mean() if not gpu_df.empty and "tokens_per_sec" in gpu_df.columns else None
        gpu_lat = gpu_df["latency_sec"].mean() if not gpu_df.empty and "latency_sec" in gpu_df.columns else None
        comp_df = pd.DataFrame({
            "Metric": ["Tokens/sec", "Latency (sec)"],
            "CPU": [f"{cpu_tps:.1f}" if cpu_tps is not None else "-", f"{cpu_lat:.2f}" if cpu_lat is not None else "-"],
            "GPU": [f"{gpu_tps:.1f}" if gpu_tps is not None else "N/A", f"{gpu_lat:.2f}" if gpu_lat is not None else "N/A"],
        })
        st.dataframe(comp_df, use_container_width=True)
        if not has_backend:
            st.caption("GPU column: N/A (no historical GPU runs logged yet).")

# ---------------- EXECUTION ----------------
if run_button:
    execution_logs = []
    run_threads, run_batch = threads, batch
    best_config = None

    if auto_optimize:
        st.info("Optimizer running before inference...")
        execution_logs.append(f"Workload detected -> {workload}")
        execution_logs.append(f"Mode -> {detected_mode}")
        execution_logs.append("Bayesian optimization started")
        with st.spinner("Running Bayesian optimization..."):
            best_params, best_score = run_bayesian_optimization(
                n_trials=n_trials,
                prompt=prompt,
                model_path=model_path,
                mode=detected_mode,
                goal_spec=goal_spec,
            )
        run_threads = best_params["threads"]
        run_batch = best_params["batch"]
        best_config = {**best_params, "model_path": model_path}
        execution_logs.append("Best config selected")
        execution_logs.append(f"Trial best score: {best_score:.2f}")

    execution_logs.append("Inference executed")

    inference_error = None
    with st.spinner("Running inference..."):
        try:
            latency, tokens_sec, ttft, output_text = run_inference_stream(
                prompt,
                run_threads,
                run_batch,
                model_path=model_path
            )
            system_info = get_system_info()
            telemetry = collect_telemetry()
            run_metrics = build_metrics(latency, tokens_sec, ttft, telemetry)
        except Exception as e:
            inference_error = str(e)
            failure_type = classify_failure(inference_error, telemetry)
            recovery = suggest_recovery(failure_type, {"threads": run_threads, "batch": run_batch}, telemetry)
            st.error(recovery["message"])
            if recovery.get("backend") == "cpu":
                st.info("Retry with CPU backend or reduce batch size.")
            run_metrics = None
            output_text = ""
            telemetry = collect_telemetry()

    if inference_error:
        st.stop()

    reasoning = generate_reasoning(workload, detected_mode, telemetry)

    controller_cfg = {"threads": run_threads, "batch": run_batch}
    controller_suggestion = adjust_for_system_pressure(controller_cfg, telemetry, run_metrics)
    if (
        controller_suggestion["threads"] != controller_cfg["threads"]
        or controller_suggestion["batch"] != controller_cfg["batch"]
    ):
        st.success(
            "**Adaptive controller (post-run):** threads {} → {}, batch {} → {} (latency + load).".format(
                controller_cfg["threads"], controller_suggestion["threads"],
                controller_cfg["batch"], controller_suggestion["batch"],
            )
        )

    st.subheader("Agent Reasoning")
    for reason in reasoning:
        st.write("-", reason)

    st.subheader("Performance Metrics")
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Latency (sec)", run_metrics["latency_sec"])
    col2.metric("Tokens/sec", run_metrics["tokens_per_sec"])
    col3.metric("TTFT (sec)", run_metrics["ttft_sec"])
    col4.metric("Decode Speed", f"{run_metrics['decode_speed']} t/s" if run_metrics.get("decode_speed") is not None else "N/A")
    col5.metric("RAM Used (%)", run_metrics["ram_used_percent"])
    st.caption("Prompt processing: {} s, Generation: {} s".format(
        run_metrics["prompt_processing_sec"], run_metrics["generation_sec"]
    ))

    st.subheader("Model Response")
    st.text_area("Inference Output", output_text or "(no output)", height=250, key="inference_output")

    st.subheader("Execution Logs")
    log_text = "\n".join(execution_logs)
    st.code(log_text)

    if best_config is not None:
        st.subheader("Best Configuration")
        st.json(best_config)

    st.subheader("System Info")
    st.json(system_info)

    log_payload = {
        "model": model_choice,
        "threads": run_threads,
        "batch": run_batch,
        "backend": backend,
        "latency_sec": run_metrics["latency_sec"],
        "tokens_per_sec": run_metrics["tokens_per_sec"],
        "ttft_sec": run_metrics["ttft_sec"],
        "cpu_percent": telemetry["cpu_percent"],
        "ram_used_percent": telemetry["ram_used_percent"],
    }
    gpu_telemetry = telemetry.get("gpu")
    if gpu_telemetry is not None:
        log_payload["gpu_util_percent"] = gpu_telemetry.get("gpu_util_percent")
        log_payload["vram_used_mb"] = gpu_telemetry.get("vram_used_mb")
        log_payload["vram_total_mb"] = gpu_telemetry.get("vram_total_mb")
    log_run(log_payload)

# ---------------- BAYESIAN OPTIMIZATION (standalone) ----------------
if bayesian_button:
    execution_logs = []
    execution_logs.append(f"Workload detected -> {workload}")
    execution_logs.append(f"Mode -> {mode}")
    execution_logs.append("Bayesian optimization started")

    with st.spinner("Running Bayesian optimization (this may take a while)..."):
        best_params, best_score = run_bayesian_optimization(
            n_trials=n_trials,
            prompt=prompt,
            model_path=model_path,
            mode=mode,
            goal_spec=goal_spec,
        )

    execution_logs.append("Best config selected")
    execution_logs.append("Inference executed")

    st.subheader("Bayesian Optimization Results")
    st.success(f"Best Score: {best_score:.2f}")
    st.json(best_params)
    st.caption(f"Optimized over {n_trials} trials using {mode} mode.")

    st.subheader("Execution Logs")
    st.code("\n".join(execution_logs))

    st.subheader("Best Configuration")
    st.json({**best_params, "model_path": model_path})
