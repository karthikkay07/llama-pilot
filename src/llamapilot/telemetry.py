"""System telemetry: CPU, RAM and (NVIDIA) GPU state.

Telemetry is a plain ``dict`` so it can be logged, serialised and shown in the
dashboard without conversion::

    {
        "cpu_percent": 37.5, "cpu_freq_mhz": 3200.0, "cpu_cores": 16,
        "ram_used_percent": 61.2, "ram_available_gb": 12.4,
        "gpu": {"name": ..., "gpu_util_percent": ..., "vram_used_mb": ...,
                "vram_total_mb": ..., "gpu_temp_c": ..., "driver_version": ...}
                or None,
    }
"""

from __future__ import annotations

import logging
import platform
import subprocess
from typing import Any

import psutil

logger = logging.getLogger(__name__)

Telemetry = dict[str, Any]

_NVIDIA_SMI_TIMEOUT_SEC = 5
_GPU_QUERY = "utilization.gpu,memory.used,memory.total,temperature.gpu,name,driver_version"


def _to_float(raw: str) -> float | None:
    try:
        return float(raw.strip().split()[0])
    except (ValueError, IndexError):
        return None


def parse_nvidia_smi(stdout: str) -> dict[str, Any] | None:
    """Parse the first GPU from ``nvidia-smi --format=csv,noheader,nounits``."""
    lines = [line for line in stdout.strip().splitlines() if line.strip()]
    if not lines:
        return None
    parts = [p.strip() for p in lines[0].split(",")]
    if len(parts) < 4:
        return None
    return {
        "name": parts[4] if len(parts) > 4 else "Unknown",
        "gpu_util_percent": _to_float(parts[0]) or 0.0,
        "vram_used_mb": _to_float(parts[1]) or 0.0,
        "vram_total_mb": _to_float(parts[2]) or 0.0,
        "gpu_temp_c": _to_float(parts[3]),
        "driver_version": parts[5] if len(parts) > 5 else "",
        "gpu_count": len(lines),
    }


def get_gpu_metrics() -> dict[str, Any] | None:
    """Metrics for the first NVIDIA GPU, or ``None`` if unavailable."""
    try:
        result = subprocess.run(
            ["nvidia-smi", f"--query-gpu={_GPU_QUERY}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=_NVIDIA_SMI_TIMEOUT_SEC,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        logger.debug("nvidia-smi unavailable: %s", exc)
        return None
    if result.returncode != 0:
        return None
    return parse_nvidia_smi(result.stdout)


def get_cpu_metrics(interval: float = 0.5) -> dict[str, Any]:
    freq = psutil.cpu_freq()
    return {
        "cpu_percent": psutil.cpu_percent(interval=interval),
        "cpu_freq_mhz": freq.current if freq else None,
        "cpu_cores": psutil.cpu_count(logical=True),
    }


def get_ram_metrics() -> dict[str, Any]:
    mem = psutil.virtual_memory()
    return {
        "ram_used_percent": mem.percent,
        "ram_available_gb": round(mem.available / 1024**3, 2),
    }


def collect_telemetry(cpu_interval: float = 0.5) -> Telemetry:
    return {**get_cpu_metrics(cpu_interval), **get_ram_metrics(), "gpu": get_gpu_metrics()}


def system_info() -> dict[str, Any]:
    """Static-ish host description for reports."""
    mem = psutil.virtual_memory()
    return {
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "cpu": platform.processor() or platform.machine(),
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "ram_total_gb": round(mem.total / 1024**3, 2),
        "ram_available_gb": round(mem.available / 1024**3, 2),
        "gpu": get_gpu_metrics(),
    }


def detect_hardware(telemetry: Telemetry) -> dict[str, Any]:
    """Flatten the GPU part of telemetry into a hardware profile."""
    gpu = telemetry.get("gpu")
    return {
        "gpu_available": gpu is not None,
        "gpu_util": gpu["gpu_util_percent"] if gpu else None,
        "vram_used": gpu["vram_used_mb"] if gpu else None,
        "vram_total": gpu["vram_total_mb"] if gpu else None,
        "cpu_cores": telemetry.get("cpu_cores"),
    }


# --------------------------------------------------------------------------
# Scenario simulation (for demos): overlay synthetic pressure on real telemetry
# --------------------------------------------------------------------------
SCENARIOS = ("Normal", "Production load", "GPU contention", "Low RAM")


def apply_scenario(telemetry: Telemetry, scenario: str) -> Telemetry:
    t = dict(telemetry)
    if scenario == "Production load":
        t["cpu_percent"] = max(t["cpu_percent"], 92)
        t["ram_used_percent"] = max(t["ram_used_percent"], 88)
    elif scenario == "GPU contention" and t.get("gpu"):
        gpu = dict(t["gpu"])
        gpu["gpu_util_percent"] = max(gpu.get("gpu_util_percent") or 0, 95)
        t["gpu"] = gpu
    elif scenario == "Low RAM":
        t["ram_used_percent"] = max(t["ram_used_percent"], 94)
    return t
