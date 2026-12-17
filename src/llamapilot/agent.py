"""The explainable agent layer: recommendations, reasoning and autonomy triggers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from llamapilot.hardware import HardwareDecision
from llamapilot.history import is_regression
from llamapilot.objectives import classify_workload, workload_to_mode
from llamapilot.telemetry import Telemetry


@dataclass(frozen=True)
class Recommendation:
    threads: int
    batch: int
    mode: str
    reasons: list[str] = field(default_factory=list)


def recommend_config(
    metrics: Mapping[str, Any],
    *,
    prompt: str = "",
    mode: str | None = None,
    historical_best: Mapping[str, Any] | None = None,
    max_threads: int = 12,
) -> Recommendation:
    """Rule-based next-config suggestion from the last run's metrics.

    Priority: a proven historical best → workload-aware rules → metric rules.
    """
    workload = classify_workload(prompt)
    mode = mode or workload_to_mode(workload)
    threads = int(metrics.get("threads", 4))
    batch = int(metrics.get("batch", 32))
    reasons = [f"Workload: {workload} → mode: {mode}"]

    if historical_best:
        reasons.append(f"Reusing historical best ({historical_best.get('tokens_per_sec', '?')} tok/s)")
        return Recommendation(int(historical_best["threads"]), int(historical_best["batch"]), mode, reasons)

    if mode == "latency":
        reasons.append("Latency mode → small batch for faster first token")
        return Recommendation(threads, min(batch, 16), mode, reasons)

    if mode == "throughput":
        reasons.append("Throughput mode → more threads")
        return Recommendation(min(threads + 2, max_threads), batch, mode, reasons)

    latency = metrics.get("latency_sec")
    tps = metrics.get("tokens_per_sec")
    if latency is not None and latency > 5:
        reasons.append(f"Latency {latency:.1f}s > 5s → smaller batch")
        return Recommendation(threads, min(batch, 16), mode, reasons)
    if tps is not None and tps < 30:
        reasons.append(f"Throughput {tps:.1f} tok/s < 30 → more threads")
        return Recommendation(min(threads + 2, max_threads), batch, mode, reasons)

    reasons.append("Current config looks healthy → keep it")
    return Recommendation(threads, batch, mode, reasons)


def explain_hardware_decision(
    workload: str, telemetry: Telemetry, hw: Mapping[str, Any], decision: HardwareDecision
) -> list[str]:
    """Human-readable rationale for the 'Why this config?' panel."""
    lines = [f"Workload classified as {workload}."]
    gpu = telemetry.get("gpu")
    if gpu is None:
        lines.append("No NVIDIA GPU detected.")
    else:
        util = gpu.get("gpu_util_percent")
        lines.append("GPU utilisation unknown." if util is None else f"GPU utilisation {util:.0f}%.")
        total = hw.get("vram_total")
        if total:
            pct = 100 * (hw.get("vram_used") or 0) / total
            level = "low" if pct < 50 else "medium" if pct < 80 else "high"
            lines.append(f"VRAM pressure {level} ({pct:.0f}%).")
    lines.append(f"CPU load {telemetry['cpu_percent']:.0f}%, RAM {telemetry['ram_used_percent']:.0f}%.")
    lines.append(f"Selected {decision.choice.upper()}: {decision.reason}.")
    return lines


class AutonomyMonitor:
    """Decides when the system should re-optimise on its own.

    Triggers: telemetry drift, throughput regression, or a hardware change.
    """

    def __init__(self, drift_cpu_pct: float = 15, drift_ram_pct: float = 15):
        self.drift_cpu_pct = drift_cpu_pct
        self.drift_ram_pct = drift_ram_pct
        self._last_telemetry: tuple[float, float] | None = None
        self._last_hardware: tuple[Any, Any] | None = None

    def _drift(self, telemetry: Telemetry) -> str | None:
        now = (telemetry["cpu_percent"], telemetry["ram_used_percent"])
        prev, self._last_telemetry = self._last_telemetry, now
        if prev is None:
            return None
        parts = []
        if abs(now[0] - prev[0]) > self.drift_cpu_pct:
            parts.append("CPU load")
        if abs(now[1] - prev[1]) > self.drift_ram_pct:
            parts.append("RAM pressure")
        return f"Telemetry drift ({', '.join(parts)}) → re-optimise" if parts else None

    def _hardware_change(self, hw: Mapping[str, Any]) -> str | None:
        key = (hw.get("gpu_available"), hw.get("vram_total"))
        prev, self._last_hardware = self._last_hardware, key
        if prev is not None and prev != key:
            return "Hardware change detected → re-optimise"
        return None

    def check(
        self,
        telemetry: Telemetry,
        hw: Mapping[str, Any],
        current_tps: float | None = None,
        baseline_tps: float | None = None,
    ) -> str | None:
        """Return a reason to re-optimise, or ``None``."""
        drift = self._drift(telemetry)
        hw_change = self._hardware_change(hw)
        if drift:
            return drift
        if is_regression(current_tps, baseline_tps):
            return "Throughput regression detected → re-optimise"
        return hw_change
