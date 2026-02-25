def analyze_load(telemetry):
    """
    Analyze current system load from telemetry.
    Returns flags for CPU high, GPU high, VRAM high.
    """
    cpu_high = telemetry["cpu_percent"] > 85

    gpu_data = telemetry.get("gpu")
    if gpu_data:
        gpu_util = gpu_data.get("gpu_util_percent") or 0
        gpu_high = gpu_util > 90

        vram_used = gpu_data.get("vram_used_mb") or 0
        vram_total = gpu_data.get("vram_total_mb") or 1
        vram_used_percent = (vram_used / vram_total * 100) if vram_total else 0
        vram_high = vram_used_percent > 85
    else:
        gpu_high = False
        vram_high = False

    return {
        "cpu_high": cpu_high,
        "gpu_high": gpu_high,
        "vram_high": vram_high,
    }
