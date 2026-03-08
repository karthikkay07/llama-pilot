import logging
import psutil
import subprocess

logger = logging.getLogger(__name__)

# Match profiler timeout so UI doesn't hang
_NVIDIA_SMI_TIMEOUT = 5


def _safe_float(val: str, default: float | None = None) -> float | None:
    try:
        s = (val or "").strip().split()[0]
        return float(s) if s else default
    except (ValueError, IndexError, AttributeError):
        return default


def get_cpu_metrics():
    return {
        "cpu_percent": psutil.cpu_percent(interval=0.5),
        "cpu_freq_mhz": psutil.cpu_freq().current if psutil.cpu_freq() else None,
        "cpu_cores": psutil.cpu_count(logical=True),
    }


def get_ram_metrics():
    mem = psutil.virtual_memory()
    return {
        "ram_used_percent": mem.percent,
        "ram_available_gb": round(mem.available / (1024**3), 2),
    }


def get_gpu_metrics():
    """Return metrics for the first GPU, or None if unavailable. Uses timeout to avoid hangs."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=_NVIDIA_SMI_TIMEOUT,
            stderr=subprocess.DEVNULL,
        )
        if result.returncode != 0 or not result.stdout or not result.stdout.strip():
            return None
        first_line = result.stdout.strip().split("\n")[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 4:
            return None
        util = _safe_float(parts[0], 0.0) or 0.0
        mem_used = _safe_float(parts[1], 0.0) or 0.0
        mem_total = _safe_float(parts[2], 0.0) or 0.0
        temp = _safe_float(parts[3])
        return {
            "gpu_util_percent": util,
            "vram_used_mb": mem_used,
            "vram_total_mb": mem_total,
            "gpu_temp_c": temp,
        }
    except (FileNotFoundError, subprocess.TimeoutExpired):
        logger.debug("nvidia-smi unavailable or timed out")
        return None
    except (ValueError, IndexError) as e:
        logger.debug("nvidia-smi parse error: %s", e)
        return None
