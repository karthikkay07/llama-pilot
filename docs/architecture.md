# Architecture

llamapilot is a feedback loop around one primitive: **run a prompt with a config and
measure it**. Everything else decides which config to run next, and explains why.

```mermaid
sequenceDiagram
    participant U as User / CLI / Dashboard
    participant T as telemetry
    participant H as hardware
    participant O as optimizers
    participant R as runner
    participant D as history

    U->>T: collect_telemetry()
    U->>H: select_hardware(workload, telemetry)
    H-->>D: DecisionTrail.record()
    U->>O: optimise(weights, template)
    loop each trial
        O->>T: safety check
        O->>O: neighbours / TPE suggestion → adjust_for_pressure
        O->>R: run(prompt, config)
        R-->>O: InferenceResult
    end
    O-->>U: OptimizationResult
    U->>D: RunHistory.append()
```

## Modules

| Module | Responsibility | Key API |
|---|---|---|
| `config` | Resolve settings from defaults → TOML → env → flags. Nothing machine-specific is hardcoded. | `load_settings()`, `Settings.resolve_model()` |
| `runner` | Execute inference. `LlamaCppRunner` streams `llama-cli`, enforces a timeout and parses both old and new llama.cpp perf output. `SimulatedRunner` is an analytic model for demos and tests. | `Runner` protocol, `InferenceConfig`, `InferenceResult` |
| `telemetry` | CPU/RAM via psutil, GPU via one `nvidia-smi` query. Demo scenarios overlay synthetic load. | `collect_telemetry()`, `apply_scenario()` |
| `objectives` | Prompt length → workload → mode → weights; goals and priorities scale them. | `compute_score()`, `weights_for_goal()` |
| `hardware` | GPU score = 0.5·affinity + 0.3·idle − 0.2·VRAM; CPU score from idle share and latency bias. `BackendSwitcher` adds hysteresis through a `Cooldown`. | `select_hardware()`, `BackendSwitcher` |
| `controller` | Back off threads/batch under CPU, RAM or latency pressure; grow batch when the GPU is idle. Map failures to recovery plans. | `adjust_for_pressure()`, `suggest_recovery()` |
| `optimizers` | Local hill-climbing with safety stops and a learned filter; Bayesian TPE over threads × batch. | `LocalSearchOptimizer`, `bayesian_optimize()` |
| `predictor` | Random forests on run history predict throughput and latency before a run. | `PerformancePredictor` |
| `agent` | Rule-based recommendations, human-readable explanations, and triggers for re-optimising (drift, regression, hardware change). | `recommend_config()`, `AutonomyMonitor` |
| `history` | Fixed-schema CSV run log, JSONL decision trail, best-config file. | `RunHistory`, `DecisionTrail` |
| `benchmarks` | Sweeps, stress tests, stability checks. | `thread_sweep()`, `stress_test()` |

## Design choices

- **State lives in objects, not module globals.** Cooldowns, autonomy monitors and the
  history location are instances, so the dashboard keeps them in `st.session_state` and
  tests build fresh ones.
- **Runners are injected.** Optimisers, benchmarks and the CLI never call a subprocess
  directly. That is why the whole test suite runs offline in a few seconds.
- **Telemetry is injectable too.** Optimisers take a `telemetry_fn`, so tests can
  simulate pressure deterministically.
- **The GPU decision is real.** Routing to GPU passes `-ngl <gpu_layers>` to llama.cpp;
  CPU runs pass `-ngl 0`.
