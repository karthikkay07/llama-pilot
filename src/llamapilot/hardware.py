"""CPU-vs-GPU routing: scoring, load analysis, safe switching with cooldown."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from llamapilot.telemetry import Telemetry

# ---------------------------------------------------------------- scoring

GPU_AFFINITY = {"throughput_sensitive": 0.9, "balanced": 0.5, "latency_sensitive": 0.2}


def gpu_idle_factor(gpu_util: float | None) -> float:
    return 0.0 if gpu_util is None else max(0.0, 1 - gpu_util / 100)


def vram_pressure(vram_used: float | None, vram_total: float | None) -> float:
    if not vram_total:
        return 1.0
    return (vram_used or 0) / vram_total


def gpu_score(workload: str, hw: dict[str, Any]) -> float:
    score = (
        0.5 * GPU_AFFINITY.get(workload, 0.2)
        + 0.3 * gpu_idle_factor(hw.get("gpu_util"))
        - 0.2 * vram_pressure(hw.get("vram_used"), hw.get("vram_total"))
    )
    return max(0.0, min(1.0, score))


def cpu_score(workload: str, telemetry: Telemetry) -> float:
    cpu_idle = max(0.0, 1 - telemetry.get("cpu_percent", 0) / 100)
    bias = 0.8 if workload == "latency_sensitive" else 0.4
    return 0.6 * cpu_idle + 0.4 * bias


@dataclass(frozen=True)
class HardwareDecision:
    choice: str  # "cpu" | "gpu"
    reason: str
    cpu_score: float
    gpu_score: float | None

    @property
    def llama_backend(self) -> str:
        return "cuda" if self.choice == "gpu" else "cpu"


def select_hardware(workload: str, telemetry: Telemetry, hw: dict[str, Any]) -> HardwareDecision:
    cpu = cpu_score(workload, telemetry)
    if not hw.get("gpu_available"):
        return HardwareDecision("cpu", "No GPU detected", cpu, None)
    gpu = gpu_score(workload, hw)
    if gpu > cpu:
        return HardwareDecision("gpu", f"GPU score higher ({gpu:.2f} > {cpu:.2f})", cpu, gpu)
    return HardwareDecision("cpu", f"CPU preferred ({cpu:.2f} >= {gpu:.2f})", cpu, gpu)


# ----------------------------------------------------------- load & safety

CPU_HIGH_PCT = 85
GPU_HIGH_PCT = 90
VRAM_HIGH_PCT = 85


def analyze_load(telemetry: Telemetry) -> dict[str, bool]:
    gpu = telemetry.get("gpu")
    gpu_high = vram_high = False
    if gpu:
        gpu_high = (gpu.get("gpu_util_percent") or 0) > GPU_HIGH_PCT
        total = gpu.get("vram_total_mb") or 0
        vram_high = bool(total) and (gpu.get("vram_used_mb") or 0) / total * 100 > VRAM_HIGH_PCT
    return {
        "cpu_high": telemetry["cpu_percent"] > CPU_HIGH_PCT,
        "gpu_high": gpu_high,
        "vram_high": vram_high,
    }


def check_system_safety(telemetry: Telemetry) -> str:
    """``"Safe"``, ``"CPU SATURATION"`` or ``"RAM CRITICAL"``."""
    if telemetry["cpu_percent"] > 95:
        return "CPU SATURATION"
    if telemetry["ram_used_percent"] > 92:
        return "RAM CRITICAL"
    return "Safe"


def is_unsafe(telemetry: Telemetry) -> bool:
    return check_system_safety(telemetry) != "Safe"


# -------------------------------------------------------------- switching


def decide_switch(current: str, load: dict[str, bool], gpu_available: bool) -> tuple[str, str]:
    if current == "gpu" and (load["gpu_high"] or load["vram_high"]):
        return "cpu", "GPU overloaded"
    if current == "cpu" and gpu_available and load["cpu_high"] and not load["gpu_high"]:
        return "gpu", "CPU saturated, GPU available"
    return current, "No switch needed"


class Cooldown:
    """Prevents backend flip-flopping by enforcing a minimum gap between switches."""

    def __init__(self, seconds: float = 20.0, clock: Callable[[], float] = time.monotonic):
        self.seconds = seconds
        self._clock = clock
        self._last: float | None = None

    def ready(self) -> bool:
        return self.remaining() == 0

    def remaining(self) -> float:
        if self._last is None:
            return 0.0
        return max(0.0, self.seconds - (self._clock() - self._last))

    def record(self) -> None:
        self._last = self._clock()


class BackendSwitcher:
    """Live adaptation loop: analyse load → decide switch → respect cooldown."""

    def __init__(self, cooldown: Cooldown | None = None):
        self.cooldown = cooldown or Cooldown()

    def evaluate(self, current: str, telemetry: Telemetry) -> tuple[str, str]:
        load = analyze_load(telemetry)
        proposed, reason = decide_switch(current, load, telemetry.get("gpu") is not None)
        if proposed == current:
            return current, reason
        if self.cooldown.ready():
            self.cooldown.record()
            return proposed, reason
        return current, f"{reason} (cooldown: {self.cooldown.remaining():.0f}s left)"
