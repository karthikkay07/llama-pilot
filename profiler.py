import logging
import os
import psutil
import platform
import subprocess
import time

logger = logging.getLogger(__name__)

# Optional short-lived cache to avoid repeated nvidia-smi in same flow (e.g. app.py)
_CACHE_TTL_SEC = float(os.environ.get("PROFILER_CACHE_TTL", "0"))
_gpu_cache: tuple[float, list | None] | None = None


def _parse_memory_mb(raw: str) -> int:
    """Parse nvidia-smi memory value to MB. Returns 0 on failure."""
    if not (raw and str(raw).strip()):
        return 0
    try:
        token = str(raw).strip().split()[0]
        return int(float(token))
    except (ValueError, IndexError):
        return 0


def get_gpu_info(use_cache: bool = True):
    """Query NVIDIA GPU info via nvidia-smi. Returns None if unavailable."""
    global _gpu_cache
    now = time.monotonic()
    if use_cache and _CACHE_TTL_SEC > 0 and _gpu_cache is not None:
        cached_at, cached = _gpu_cache
        if now - cached_at <= _CACHE_TTL_SEC:
            return cached
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if out.returncode != 0 or not out.stdout.strip():
            logger.debug("nvidia-smi returned empty or non-zero: returncode=%s", out.returncode)
            return None
        gpus = []
        for line in out.stdout.strip().split("\n"):
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 5:
                gpus.append({
                    "name": parts[0] or "Unknown",
                    "memory_total_mb": _parse_memory_mb(parts[1]),
                    "memory_used_mb": _parse_memory_mb(parts[2]),
                    "memory_free_mb": _parse_memory_mb(parts[3]),
                    "driver_version": parts[4] or "",
                })
        result = gpus if gpus else None
        if _CACHE_TTL_SEC > 0:
            _gpu_cache = (now, result)
        return result
    except FileNotFoundError:
        logger.debug("nvidia-smi not found")
        return None
    except subprocess.TimeoutExpired:
        logger.warning("nvidia-smi timed out after 5s")
        return None
    except ValueError as e:
        logger.debug("nvidia-smi parse error: %s", e)
        return None


def get_system_info(use_cache: bool = True):
    mem = psutil.virtual_memory()
    gpu = get_gpu_info(use_cache=use_cache)
    info = {
        "os": platform.system(),
        "cpu": platform.processor(),
        "cpu_cores": psutil.cpu_count(logical=True),
        "ram_total_gb": round(mem.total / (1024**3), 2),
        "ram_available_gb": round(mem.available / (1024**3), 2),
        "ram_used_percent": mem.percent,
    }
    info["gpu"] = gpu
    return info


def get_system_health(use_cache: bool = True):
    """
    Return a simple health status for monitoring: ok, degraded, or critical.
    Based on RAM pressure and (if present) GPU VRAM pressure.
    """
    mem = psutil.virtual_memory()
    gpu_list = get_gpu_info(use_cache=use_cache)
    status = "ok"
    reasons = []
    if mem.percent >= 95:
        status = "critical"
        reasons.append("ram_near_full")
    elif mem.percent >= 85:
        if status != "critical":
            status = "degraded"
        reasons.append("ram_high")
    if gpu_list:
        for i, gpu in enumerate(gpu_list):
            total = gpu.get("memory_total_mb") or 0
            used = gpu.get("memory_used_mb") or 0
            if total > 0 and (used / total) >= 0.98:
                status = "critical" if status != "critical" else status
                reasons.append(f"gpu{i}_vram_near_full")
            elif total > 0 and (used / total) >= 0.90:
                if status != "critical":
                    status = "degraded"
                reasons.append(f"gpu{i}_vram_high")
    return {"status": status, "reasons": reasons, "ram_used_percent": mem.percent}


def clear_profiler_cache():
    """Clear the optional GPU cache (e.g. after hardware change or for tests)."""
    global _gpu_cache
    _gpu_cache = None


def export_system_info_to_json(filepath: str, use_cache: bool = True) -> None:
    """Write current system info to a JSON file (e.g. for debugging or reports)."""
    import json
    info = get_system_info(use_cache=use_cache)
    # Convert non-JSON-serializable values if any
    with open(filepath, "w") as f:
        json.dump(info, f, indent=2)


if __name__ == "__main__":
    info = get_system_info()
    for k, v in info.items():
        if k == "gpu" and v is not None:
            for i, g in enumerate(v):
                print(f"gpu[{i}] {g.get('name', '')}: {g.get('memory_used_mb', 0)}/{g.get('memory_total_mb', 0)} MiB used, driver {g.get('driver_version', '')}")
        elif k != "gpu":
            print(f"{k}: {v}")
    if info.get("gpu") is None:
        print("gpu: None (no NVIDIA GPU or nvidia-smi not available)")