"""Configuration search: telemetry-aware local search and Bayesian (TPE) search.

Both optimisers share the same contract: given a :class:`Runner`, a prompt and
objective weights, return an :class:`OptimizationResult` with every trial.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import psutil

from llamapilot.controller import MAX_BATCH, MIN_BATCH, adjust_for_pressure
from llamapilot.hardware import check_system_safety
from llamapilot.objectives import Weights, compute_score
from llamapilot.predictor import PerformancePredictor
from llamapilot.runner import InferenceConfig, Runner
from llamapilot.telemetry import Telemetry, collect_telemetry


@dataclass(frozen=True)
class Trial:
    config: InferenceConfig
    metrics: dict[str, Any]
    score: float


@dataclass
class OptimizationResult:
    best_config: InferenceConfig
    best_metrics: dict[str, Any]
    best_score: float
    trials: list[Trial] = field(default_factory=list)
    stop_reason: str = ""


TrialCallback = Callable[[Trial], None]


def evaluate(runner: Runner, prompt: str, config: InferenceConfig) -> dict[str, Any]:
    result = runner.run(prompt, config)
    return {
        "latency_sec": result.latency_sec,
        "tokens_per_sec": result.tokens_per_sec,
        "ttft_sec": result.ttft_sec,
        "ram_used_percent": psutil.virtual_memory().percent,
    }


# --------------------------------------------------------------------------
# Local search
# --------------------------------------------------------------------------


def neighbours(
    config: InferenceConfig, telemetry: Telemetry | None, max_threads: int
) -> list[InferenceConfig]:
    """±2 threads × {½, 1, 2}× batch; only shrink when the host is under pressure."""
    high_pressure = telemetry is not None and (
        telemetry["cpu_percent"] > 85 or telemetry["ram_used_percent"] > 85
    )
    t, b = config.threads, config.batch
    if high_pressure:
        thread_opts, batch_opts = [t - 2, t], [b // 2, b]
    else:
        thread_opts, batch_opts = [t - 2, t, t + 2], [b // 2, b, b * 2]
    return [
        config.with_(threads=tt, batch=bb)
        for tt in thread_opts
        for bb in batch_opts
        if 1 <= tt <= max_threads and MIN_BATCH <= bb <= MAX_BATCH
    ]


class LocalSearchOptimizer:
    """Hill-climbing over threads/batch with safety stops and a learned filter."""

    def __init__(
        self,
        runner: Runner,
        prompt: str,
        weights: Weights,
        *,
        max_threads: int,
        max_iterations: int = 5,
        predictor: PerformancePredictor | None = None,
        telemetry_fn: Callable[[], Telemetry] = collect_telemetry,
        on_trial: TrialCallback | None = None,
    ):
        self.runner = runner
        self.prompt = prompt
        self.weights = weights
        self.max_threads = max_threads
        self.max_iterations = max_iterations
        self.predictor = predictor
        self.telemetry_fn = telemetry_fn
        self.on_trial = on_trial

    def _trial(self, config: InferenceConfig) -> Trial:
        metrics = evaluate(self.runner, self.prompt, config)
        trial = Trial(config, metrics, compute_score(metrics, self.weights))
        if self.on_trial:
            self.on_trial(trial)
        return trial

    def run(self, baseline: InferenceConfig) -> OptimizationResult:
        best = self._trial(baseline)
        trials = [best]
        seen = {(baseline.threads, baseline.batch)}
        stop_reason = f"Reached max iterations ({self.max_iterations})"

        for _ in range(self.max_iterations):
            telemetry = self.telemetry_fn()
            safety = check_system_safety(telemetry)
            if safety != "Safe":
                stop_reason = f"Stopped for safety: {safety}"
                break

            improved = False
            incumbent = best
            for candidate in neighbours(incumbent.config, telemetry, self.max_threads):
                candidate, _ = adjust_for_pressure(candidate, telemetry)
                key = (candidate.threads, candidate.batch)
                if key in seen:
                    continue
                seen.add(key)

                if self.predictor is not None:
                    predicted = self.predictor.predict(candidate.threads, candidate.batch)
                    best_tps = best.metrics.get("tokens_per_sec") or 0
                    if predicted.tokens_per_sec is not None and predicted.tokens_per_sec < best_tps:
                        continue

                trial = self._trial(candidate)
                trials.append(trial)
                if trial.score > best.score:
                    best, improved = trial, True

            if not improved:
                stop_reason = "Converged: no better neighbour"
                break

        return OptimizationResult(best.config, best.metrics, best.score, trials, stop_reason)


# --------------------------------------------------------------------------
# Bayesian optimisation (Optuna TPE)
# --------------------------------------------------------------------------


def bayesian_optimize(
    runner: Runner,
    prompt: str,
    weights: Weights,
    template: InferenceConfig,
    *,
    n_trials: int = 15,
    max_threads: int,
    batch_range: tuple[int, int] = (8, 128),
    seed: int | None = None,
    on_trial: TrialCallback | None = None,
) -> OptimizationResult:
    """Search threads × batch with Optuna's TPE sampler; ``template`` fixes model/backend."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    trials: list[Trial] = []

    def objective(ot: optuna.Trial) -> float:
        config = template.with_(
            threads=ot.suggest_int("threads", 1, max_threads),
            batch=ot.suggest_int("batch", batch_range[0], batch_range[1], step=8),
        )
        metrics = evaluate(runner, prompt, config)
        trial = Trial(config, metrics, compute_score(metrics, weights))
        trials.append(trial)
        if on_trial:
            on_trial(trial)
        return trial.score

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    best = trials[study.best_trial.number]
    return OptimizationResult(best.config, best.metrics, best.score, trials, f"Completed {n_trials} trials")
