import streamlit as st
from runner import run_inference
from profiler import get_system_info
from system_monitor import get_cpu_metrics, get_ram_metrics, get_gpu_metrics
from telemetry import collect_telemetry
from safety_guard import check_system_safety
from adaptive_controller import adjust_for_system_pressure
from metrics import build_metrics
from bayesian_optimiser import run_bayesian_optimization
from workload_classifier import classify_workload
from workload_strategy import map_workload_to_mode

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

# ---------------- MODEL PATH ----------------
MODEL_PATHS = {
    "Q4_K_M": r"C:\Users\karth\llama.cpp\models\tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
    "Q8_0": r"C:\Users\karth\llama.cpp\models\tinyllama-1.1b-chat-v1.0.Q8_0.gguf"
}

model_path = MODEL_PATHS[model_choice]

# ---------------- MAIN PANEL ----------------
prompt = st.text_area(
    "Enter Prompt",
    "Explain GPUs simply."
)

# Workload intelligence
workload = classify_workload(prompt)
detected_mode = map_workload_to_mode(workload)
st.info(f"Workload Type: {workload}")
st.info(f"Optimization Strategy: {detected_mode}")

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

telemetry = collect_telemetry()
safety_status = check_system_safety(telemetry)

p1, p2, p3 = st.columns(3)
p1.metric("CPU Load", f"{telemetry['cpu_percent']}%")
p2.metric("RAM Pressure", f"{telemetry['ram_used_percent']}%")
p3.metric("Safety Status", safety_status)

current_cfg = {"threads": threads, "batch": batch, "model_path": model_path}
adjusted = adjust_for_system_pressure(current_cfg, telemetry)
if adjusted["threads"] != threads or adjusted["batch"] != batch:
    st.caption("Adaptive adjustments under pressure: "
               f"threads {threads} → {adjusted['threads']}, batch {batch} → {adjusted['batch']}")
else:
    st.caption("No adaptive adjustments (load within safe range).")

# ---------------- EXECUTION ----------------
if run_button:

    with st.spinner("Running inference..."):

        latency, tokens_sec, ttft = run_inference(
            prompt,
            threads,
            batch,
            model_path=model_path
        )

        system_info = get_system_info()
        telemetry = collect_telemetry()
        run_metrics = build_metrics(latency, tokens_sec, ttft, telemetry)

    # ---------------- OUTPUT ----------------
    st.subheader("Performance Metrics")

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric("Latency (sec)", run_metrics["latency_sec"])
    col2.metric("Tokens/sec", run_metrics["tokens_per_sec"])
    col3.metric("TTFT (sec)", run_metrics["ttft_sec"])
    col4.metric("Decode Speed", f"{run_metrics['decode_speed']} t/s" if run_metrics.get("decode_speed") is not None else "N/A")
    col5.metric("RAM Used (%)", run_metrics["ram_used_percent"])

    st.caption("Prompt processing: {} s · Generation: {} s".format(
        run_metrics["prompt_processing_sec"], run_metrics["generation_sec"]
    ))

    st.subheader("System Info")
    st.json(system_info)

# ---------------- BAYESIAN OPTIMIZATION ----------------
if bayesian_button:
    with st.spinner("Running Bayesian optimization (this may take a while)..."):
        best_params, best_score = run_bayesian_optimization(
            n_trials=n_trials,
            prompt=prompt,
            model_path=model_path,
            mode=mode
        )
    
    st.subheader("Bayesian Optimization Results")
    st.success(f"Best Score: {best_score:.2f}")
    st.json(best_params)
    
    st.caption(f"Optimized over {n_trials} trials using {mode} mode.")
