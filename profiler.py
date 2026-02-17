import psutil
import platform
import subprocess

def get_gpu_info():
    """Query NVIDIA GPU info via nvidia-smi. Returns None if unavailable."""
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
            return None
        gpus = []
        for line in out.stdout.strip().split("\n"):
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 5:
                gpus.append({
                    "name": parts[0],
                    "memory_total_mb": int(parts[1].strip().split()[0]) if parts[1] else 0,
                    "memory_used_mb": int(parts[2].strip().split()[0]) if parts[2] else 0,
                    "memory_free_mb": int(parts[3].strip().split()[0]) if parts[3] else 0,
                    "driver_version": parts[4],
                })
        return gpus if gpus else None
    except (FileNotFoundError, subprocess.TimeoutExpired, ValueError):
        return None

def get_system_info():
    mem = psutil.virtual_memory()
    gpu = get_gpu_info()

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