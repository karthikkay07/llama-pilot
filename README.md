## Understanding GPU – LLM Performance Optimizer

This project is a **GPU‑aware LLM performance lab** built around `llama.cpp` and Streamlit.  
It lets you **see, optimise, and explain** how different configurations (CPU vs GPU, threads, batch size, quantisation) affect:

- Latency, tokens/sec, TTFT, decode speed
- CPU / RAM / GPU utilisation and “system pressure”
- Hardware routing (CPU vs GPU) and auto‑optimization decisions

It is designed for **demos, teaching, and experimentation** rather than production serving.

---

## 1. Prerequisites

- Python 3.10+
- `llama.cpp` built on your machine
- At least one `gguf` model file, e.g. TinyLlama quantised variants
- `nvidia-smi` available if you want GPU telemetry

Install Python dependencies:

```bash
pip install -r requirements.txt
```

By default the app expects TinyLlama models at:

- `C:\Users\karth\llama.cpp\models\tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf`
- `C:\Users\karth\llama.cpp\models\tinyllama-1.1b-chat-v1.0.Q8_0.gguf`

Update `MODEL_PATHS` in `app.py` if your paths differ.

---

## 2. Running the Streamlit dashboard

From the repo root:

```bash
streamlit run app.py
```

In the UI you can:

- **Select model** (e.g. Q4_K_M vs Q8_0)
- **Set optimisation mode**: balanced / latency / throughput / memory
- **Adjust threads and batch size**
- **Enable Auto‑Optimization** (Bayesian + meta‑learner)
- **Set goal & priority** (e.g. minimise latency vs maximise throughput)
- **Type any prompt** (or leave blank to use the default)

Key panels:

- **Hardware Decision & Live Hardware Adaptation**  
  Shows chosen backend (CPU/GPU), switching decisions under load, and cooldown.
- **System Telemetry & System Pressure**  
  CPU, RAM, GPU usage, and safety status.
- **Adaptive Batch Size Controller**  
  Suggested threads/batch based on latency and system load.
- **Performance History & Hardware Saturation Visualiser**  
  Historical tokens/sec, latency, CPU/GPU saturation, and batch‑vs‑latency scatter.
- **Agent Reasoning & “Why this config?”**  
  Human‑readable rationale plus feature‑level explanation (CPU vs GPU scores).

---

## 3. Command‑line tools

All commands assume you are in the repo root with `PYTHONPATH=.` set if needed.

### 3.1 Auto optimiser

Runs an offline search over configurations and saves the best one to `best_config.json`:

```bash
python auto_optimiser.py
```

### 3.2 Simple benchmark

Sweep different thread counts on the current prompt:

```bash
python benchmark.py
```

Outputs a small table of threads vs latency / tokens/sec.

### 3.3 Quantisation comparison

Compare quantised models and log results to `logs/benchmark_history.csv`:

```bash
python quant_benchmark.py
```

### 3.4 Stress test & degradation detection

Run a multi‑iteration stress test and write:

- `stress_report.csv` – tabular summary  
- `stress_report.json` – detailed runs and telemetry

```bash
python stress_test.py
```

---

## 4. Prompt control

The system uses a shared prompt configuration module:

- `PROMPT` environment variable (if set) overrides the default.
- You can manage prompts via:
  - `prompt_config.get_prompt()`
  - `prompt_config.set_prompt_for_run(prompt)`

Example:

```bash
set PROMPT="Explain GPUs simply."
python benchmark.py
```

---

## 5. Development & linting

Run Ruff and tests locally:

```bash
ruff check .
pytest
```

The GitHub Actions CI workflow will run these on push and pull requests for the main branches.

---

## 6. Notes

- This is a **local experimentation tool**. It shells out to `llama.cpp` binaries, so make sure those are built and on your PATH (or adjust the runner accordingly).
- Logs are written under `logs/`:
  - `benchmark_history.csv` for optimisation and history
  - `decision_trail.jsonl` for hardware decisions

