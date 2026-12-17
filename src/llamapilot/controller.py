"""Runtime control: pressure-aware config adjustment and failure recovery."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from llamapilot.runner import InferenceConfig
from llamapilot.telemetry import Telemetry

MIN_BATCH = 8
MAX_BATCH = 512


@dataclass(frozen=True)
class PressureThresholds:
    latency_spike_sec: float = 5.0
    cpu_pressure_pct: float = 80
    ram_pressure_pct: float = 80
    gpu_idle_pct: float = 45
    healthy_cpu_pct: float = 75
    healthy_ram_pct: float = 75


def adjust_for_pressure(
    config: InferenceConfig,
    telemetry: Telemetry,
    metrics: Mapping[str, Any] | None = None,
    thresholds: PressureThresholds = PressureThresholds(),
) -> tuple[InferenceConfig, list[str]]:
    """Suggest a safer/faster config given live load. Returns ``(config, reasons)``."""
    threads, batch = config.threads, config.batch
    reasons: list[str] = []

    latency = (metrics or {}).get("latency_sec")
    latency_spike = latency is not None and latency > thresholds.latency_spike_sec
    if latency_spike:
        batch = max(MIN_BATCH, batch // 2)
        reasons.append(f"latency {latency:.1f}s > {thresholds.latency_spike_sec}s → halve batch")

    if telemetry["cpu_percent"] > thresholds.cpu_pressure_pct:
        threads = max(1, threads - 2)
        reasons.append(f"CPU {telemetry['cpu_percent']:.0f}% → fewer threads")

    if telemetry["ram_used_percent"] > thresholds.ram_pressure_pct:
        batch = max(MIN_BATCH, batch // 2)
        reasons.append(f"RAM {telemetry['ram_used_percent']:.0f}% → smaller batch")

    gpu_util = (telemetry.get("gpu") or {}).get("gpu_util_percent")
    healthy = (
        telemetry["cpu_percent"] < thresholds.healthy_cpu_pct
        and telemetry["ram_used_percent"] < thresholds.healthy_ram_pct
    )
    if gpu_util is not None and gpu_util < thresholds.gpu_idle_pct and healthy and not latency_spike:
        batch = min(MAX_BATCH, int(batch * 1.5))
        reasons.append(f"GPU idle ({gpu_util:.0f}%) and system healthy → larger batch")

    return config.with_(threads=threads, batch=batch), reasons


# ------------------------------------------------------------------ recovery

FAILURE_TYPES = ("gpu_oom", "timeout", "ram_pressure", "unknown")


@dataclass(frozen=True)
class RecoveryPlan:
    action: str | None
    message: str
    overrides: dict[str, Any] = field(default_factory=dict)

    def apply(self, config: InferenceConfig) -> InferenceConfig:
        return config.with_(**self.overrides) if self.overrides else config


def classify_failure(message: str, telemetry: Telemetry | None = None) -> str:
    msg = (message or "").lower()
    if "out of memory" in msg or "oom" in msg or ("cuda" in msg and "memory" in msg):
        return "gpu_oom"
    if "timeout" in msg or "timed out" in msg:
        return "timeout"
    if (telemetry or {}).get("ram_used_percent", 0) > 92:
        return "ram_pressure"
    return "unknown"


def suggest_recovery(failure_type: str, config: InferenceConfig) -> RecoveryPlan:
    if failure_type == "gpu_oom":
        return RecoveryPlan("cpu_fallback", "GPU memory insufficient → fall back to CPU", {"backend": "cpu"})
    if failure_type == "timeout":
        return RecoveryPlan(
            "reduce_batch", "Timed out → halve batch", {"batch": max(MIN_BATCH, config.batch // 2)}
        )
    if failure_type == "ram_pressure":
        return RecoveryPlan(
            "safer_config",
            "RAM pressure → smaller batch, fewer threads",
            {"batch": max(MIN_BATCH, config.batch // 2), "threads": max(1, config.threads - 2)},
        )
    return RecoveryPlan(None, "Unknown failure; retry or reduce load.")
