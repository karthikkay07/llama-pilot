import psutil
import subprocess

def get_cpu_metrics():
    return {
        "cpu_percent": psutil.cpu_percent(interval=0.5),
        "cpu_freq_mhz": psutil.cpu_freq().current if psutil.cpu_freq() else None,
        "cpu_cores": psutil.cpu_count(logical=True)
    }

def get_ram_metrics():
    mem = psutil.virtual_memory()
    return {
        "ram_used_percent": mem.percent,
        "ram_available_gb": round(mem.available / (1024**3), 2)
    }

def get_gpu_metrics():
    try:
        result = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits"
            ],
            stderr=subprocess.DEVNULL
        ).decode("utf-8").strip()

        util, mem_used, mem_total, temp = result.split(",")

        return {
            "gpu_util_percent": float(util),
            "vram_used_mb": float(mem_used),
            "vram_total_mb": float(mem_total),
            "gpu_temp_c": float(temp)
        }

    except Exception:
        return None  # No GPU / nvidia-smi unavailable
