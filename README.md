<div align="center">

# 🦙 llamapilot

**A telemetry-aware autopilot for local LLM inference on [llama.cpp](https://github.com/ggml-org/llama.cpp).**

llamapilot watches your CPU, RAM and GPU, routes each workload to the right backend,
and searches for the fastest `threads × batch` setup. It explains every decision it makes.

[![CI](https://github.com/karthikkay07/llamapilot/actions/workflows/ci.yml/badge.svg)](https://github.com/karthikkay07/llamapilot/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

</div>

---

## Why

The speed of a local LLM depends on settings most people never tune: thread count,
batch size, quantisation and whether layers go to the GPU. The best values change
with the prompt, the model and whatever else the machine is busy with.

llamapilot treats this as a closed-loop control problem:

| | |
|---|---|
| 🧭 **Hardware routing** | Scores CPU vs GPU from workload type, utilisation and VRAM pressure. Switches live, with a cooldown so it doesn't flip-flop. |
| 🔎 **Two optimisers** | Bayesian search (Optuna TPE) and a telemetry-aware local search that backs off under pressure and skips configs a random-forest meta-learner predicts will be worse. |
| 🎯 **Goal-driven objectives** | Score = throughput − latency − memory, with weights from the workload (short prompt → latency, long → throughput) or an explicit goal and priority. |
| 🛡️ **Safety & recovery** | Stops the search on CPU saturation or critical RAM. Classifies failures (GPU OOM, timeout, RAM) and proposes a fallback config. |
| 🧠 **Explainable** | Every routing decision lands in a JSONL audit trail, and the dashboard answers *"why this config?"* in plain language. |
| 📈 **Benchmarks** | Thread, batch and model/quantisation sweeps, plus stress tests that detect throughput degradation and check stability. |
| 🧪 **Runs without a GPU** | A built-in simulated runner models realistic trade-offs, so you can try everything (CLI, optimisers, dashboard) with no model downloaded. |

## Quick start

```bash
pip install "llamapilot[dashboard] @ git+https://github.com/karthikkay07/llamapilot"
```

Try it with no model or GPU, using the simulator:

```bash
llamapilot --help
llamapilot run --runner simulated
llamapilot optimize --runner simulated --trials 20
llamapilot dashboard --runner simulated
```

Then point it at real llama.cpp:

```bash
export LLAMAPILOT_LLAMA_CLI=~/llama.cpp/build/bin/llama-cli
llamapilot sysinfo
llamapilot run -m ~/models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf -t 8 -b 64
llamapilot optimize -m ~/models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf --goal maximize_throughput
```

## Commands

| Command | What it does |
|---|---|
| `llamapilot sysinfo` | Host description plus live CPU / RAM / GPU telemetry |
| `llamapilot run` | One inference with automatic CPU/GPU routing (`--backend auto`); logged to history |
| `llamapilot recommend` | Runs once, then suggests a better config and explains why |
| `llamapilot optimize` | `--strategy bayesian` (default) or `local`; saves the best config |
| `llamapilot bench threads\|batch\|models` | Parameter sweeps; `models` compares every model in your config |
| `llamapilot stress` | Repeated runs with degradation and stability checks; writes CSV + JSON reports |
| `llamapilot history` | Logged runs and the best config found so far |
| `llamapilot dashboard` | The Streamlit control panel |

Every command accepts `--json` for machine-readable output, plus `--runner`, `--model`,
`--prompt`, `--config` and `--data-dir`.

## Configuration

Settings come from defaults, then `llamapilot.toml` (or `$LLAMAPILOT_CONFIG`), then
`LLAMAPILOT_*` environment variables, then CLI flags. See
[`llamapilot.example.toml`](llamapilot.example.toml):

```toml
llama_cli = "~/llama.cpp/build/bin/llama-cli"
default_model = "q4"

[models]
q4 = "~/models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
q8 = "~/models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf"
```

| Env var | Meaning | Default |
|---|---|---|
| `LLAMAPILOT_LLAMA_CLI` | Path to `llama-cli` | `llama-cli` on `PATH` |
| `LLAMAPILOT_MODEL` | Model key or `.gguf` path | first in `[models]` |
| `LLAMAPILOT_RUNNER` | `llama.cpp` or `simulated` | `llama.cpp` |
| `LLAMAPILOT_DATA_DIR` | History, decision trail, best config | `./.llamapilot` |
| `LLAMAPILOT_GPU_LAYERS` | `-ngl` used when routed to GPU | `99` |
| `LLAMAPILOT_N_PREDICT` / `LLAMAPILOT_TIMEOUT` | Tokens to generate / per-run timeout (s) | `128` / `300` |

## Using it as a library

```python
from llamapilot import InferenceConfig, SimulatedRunner
from llamapilot.objectives import weights_for_goal
from llamapilot.optimizers import bayesian_optimize

runner = SimulatedRunner()  # or LlamaCppRunner(load_settings())
result = bayesian_optimize(
    runner,
    "Explain GPUs simply.",
    weights_for_goal("maximize_throughput"),
    InferenceConfig(threads=4, batch=32),
    n_trials=20,
    max_threads=16,
    seed=0,
)
print(result.best_config, result.best_metrics)
```

Any object with `run(prompt, config) -> InferenceResult` works as a runner, so adding
another backend (an HTTP server, vLLM, Ollama) is one small class.

## How it works

```mermaid
flowchart LR
    P[Prompt] --> W[Workload classifier]
    T[Telemetry<br/>psutil + nvidia-smi] --> H[Hardware selector]
    W --> H
    H --> S[Backend switcher<br/>+ cooldown]
    S --> C[Pressure controller]
    W --> O[Objective weights]
    C --> OPT[Optimiser<br/>Bayesian / local search]
    O --> OPT
    M[Meta-learner<br/>random forest] -.filters.-> OPT
    OPT --> R[Runner<br/>llama.cpp / simulated]
    R --> HIST[(Run history)]
    HIST --> M
    H --> TRAIL[(Decision trail)]
```

More detail in [docs/architecture.md](docs/architecture.md).

## Project layout

```
src/llamapilot/
├── cli.py          # `llamapilot` entry point
├── dashboard.py    # Streamlit UI
├── config.py       # Settings: TOML + env + flags
├── runner.py       # LlamaCppRunner, SimulatedRunner, output parsing
├── telemetry.py    # CPU / RAM / GPU metrics, demo scenarios
├── objectives.py   # workload classification, weights, scoring
├── hardware.py     # CPU-vs-GPU scoring, load analysis, switching
├── controller.py   # pressure-aware tuning, failure recovery
├── optimizers.py   # local search + Bayesian (Optuna)
├── predictor.py    # random-forest meta-learner
├── agent.py        # recommendations, explanations, autonomy triggers
├── history.py      # run log, decision trail, regression detection
└── benchmarks.py   # sweeps, stress tests, stability checks
```

## Development

```bash
git clone https://github.com/karthikkay07/llamapilot && cd llamapilot
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,dashboard]"
pre-commit install
pytest --cov        # the whole suite runs offline on the simulated runner
ruff check . && ruff format --check . && mypy src
```

See [CONTRIBUTING.md](CONTRIBUTING.md). Ideas and roadmap are tracked in
[issues](https://github.com/karthikkay07/llamapilot/issues).

## Roadmap

- [ ] More runners: `llama-server` HTTP API, Ollama, vLLM
- [ ] AMD (ROCm) and Apple Silicon (Metal) GPU telemetry
- [ ] Tune `--ctx-size`, `--flash-attn` and partial `-ngl` offload
- [ ] Multi-objective Pareto front view in the dashboard
- [ ] Publish to PyPI

## License

[MIT](LICENSE)
