def detect_hardware(telemetry):

    gpu = telemetry.get("gpu")

    return {
        "gpu_available": gpu is not None,
        "gpu_util": gpu["gpu_util_percent"] if gpu else None,
        "vram_used": gpu["vram_used_mb"] if gpu else None,
        "vram_total": gpu["vram_total_mb"] if gpu else None,
        "cpu_cores": telemetry.get("cpu_cores"),
    }
