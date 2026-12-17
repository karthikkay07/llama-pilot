"""Parameter sweeps, quantisation comparison and stress testing."""

from __future__ import annotations

import csv
import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from llamapilot.history import is_degraded
from llamapilot.runner import InferenceConfig, InferenceError, Runner
from llamapilot.telemetry import Telemetry, collect_telemetry


def sweep(runner: Runner, prompt: str, configs: Iterable[InferenceConfig]) -> pd.DataFrame:
    rows = []
    for cfg in configs:
        result = runner.run(prompt, cfg)
        rows.append(
            {
                "threads": cfg.threads,
                "batch": cfg.batch,
                "backend": cfg.backend,
                "model": Path(cfg.model_path).name if cfg.model_path else None,
                "latency_sec": result.latency_sec,
                "tokens_per_sec": result.tokens_per_sec,
                "ttft_sec": result.ttft_sec,
            }
        )
    return pd.DataFrame(rows)


def thread_sweep(runner: Runner, prompt: str, base: InferenceConfig, threads: Sequence[int]) -> pd.DataFrame:
    return sweep(runner, prompt, (base.with_(threads=t) for t in threads))


def batch_sweep(runner: Runner, prompt: str, base: InferenceConfig, batches: Sequence[int]) -> pd.DataFrame:
    return sweep(runner, prompt, (base.with_(batch=b) for b in batches))


def model_sweep(runner: Runner, prompt: str, base: InferenceConfig, models: dict[str, str]) -> pd.DataFrame:
    """Compare quantisations (or any set of models) at a fixed config."""
    df = sweep(runner, prompt, (base.with_(model_path=p) for p in models.values()))
    df["model"] = list(models)
    return df


# --------------------------------------------------------------------------
# Stress testing
# --------------------------------------------------------------------------


def check_stability(runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """No crashes, no runaway metrics, and throughput CV < 0.5."""
    if not runs:
        return {"passed": False, "no_crashes": True, "no_runaway": False,
                "consistent_metrics": False, "message": "No runs to check"}  # fmt: skip

    no_crashes = all(r.get("latency_sec") is not None and r.get("tokens_per_sec") is not None for r in runs)
    latencies = [r["latency_sec"] for r in runs if r.get("latency_sec") is not None]
    tps = [r["tokens_per_sec"] for r in runs if r.get("tokens_per_sec") is not None]

    no_runaway = bool(latencies) and 0 < max(latencies) < 600 and all(0 < t < 10_000 for t in tps)

    consistent = True
    if len(tps) >= 2:
        mean = sum(tps) / len(tps)
        std = (sum((t - mean) ** 2 for t in tps) / len(tps)) ** 0.5
        consistent = (std / mean if mean else 0) < 0.5

    passed = no_crashes and no_runaway and consistent
    issues = [name for ok, name in ((no_crashes, "crashes"), (no_runaway, "runaway"),
                                    (consistent, "high variance")) if not ok]  # fmt: skip
    return {
        "passed": passed,
        "no_crashes": no_crashes,
        "no_runaway": no_runaway,
        "consistent_metrics": consistent,
        "message": "Stable" if passed else "Issues: " + ", ".join(issues),
    }


@dataclass
class StressReport:
    runs: list[dict[str, Any]] = field(default_factory=list)
    stability: dict[str, Any] = field(default_factory=dict)

    @property
    def degraded_count(self) -> int:
        return sum(1 for r in self.runs if r.get("degraded"))

    def write(self, out_dir: str | Path) -> tuple[Path, Path]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        csv_path, json_path = out / "stress_report.csv", out / "stress_report.json"
        if self.runs:
            with csv_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(self.runs[0]))
                writer.writeheader()
                writer.writerows(self.runs)
        summary = {"total_runs": len(self.runs), "degraded_count": self.degraded_count,
                   "stability": self.stability}  # fmt: skip
        json_path.write_text(json.dumps({"summary": summary, "runs": self.runs}, indent=2))
        return csv_path, json_path


def stress_test(
    runner: Runner,
    prompts: Sequence[str],
    config: InferenceConfig,
    *,
    iterations: int = 5,
    max_drop: float = 0.15,
    telemetry_fn: Callable[[], Telemetry] = lambda: collect_telemetry(cpu_interval=0.1),
    on_run: Callable[[dict[str, Any]], None] | None = None,
) -> StressReport:
    """Repeat prompts and flag throughput degradation versus the first run."""
    report = StressReport()
    baseline: float | None = None
    for i in range(iterations):
        for prompt in prompts:
            before = telemetry_fn()
            row: dict[str, Any] = {"iteration": i, "prompt": prompt[:50],
                                   "cpu_before": before["cpu_percent"],
                                   "ram_before": before["ram_used_percent"]}  # fmt: skip
            try:
                result = runner.run(prompt, config)
            except InferenceError as exc:
                row.update(latency_sec=None, tokens_per_sec=None, ttft_sec=None,
                           cpu_after=None, ram_after=None, degraded=False, error=str(exc))  # fmt: skip
            else:
                after = telemetry_fn()
                if baseline is None:
                    baseline = result.tokens_per_sec
                row.update(
                    latency_sec=result.latency_sec,
                    tokens_per_sec=result.tokens_per_sec,
                    ttft_sec=result.ttft_sec,
                    cpu_after=after["cpu_percent"],
                    ram_after=after["ram_used_percent"],
                    degraded=is_degraded(baseline, result.tokens_per_sec, max_drop),
                    error=None,
                )
            report.runs.append(row)
            if on_run:
                on_run(row)
    report.stability = check_stability(report.runs)
    return report
