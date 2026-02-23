from gpu_affinity import estimate_gpu_affinity, gpu_idle_factor, vram_pressure


def compute_gpu_score(workload, hw):

    affinity = estimate_gpu_affinity(workload)
    idle = gpu_idle_factor(hw.get("gpu_util"))
    vram = vram_pressure(hw.get("vram_used") or 0, hw.get("vram_total") or 1)

    score = (
        0.5 * affinity
        + 0.3 * idle
        - 0.2 * vram
    )

    return max(0, min(1, score))


def compute_cpu_score(workload, telemetry):

    cpu_idle = max(0, 1 - telemetry.get("cpu_percent", 0) / 100)

    if workload == "latency_sensitive":
        bias = 0.8
    else:
        bias = 0.4

    return 0.6 * cpu_idle + 0.4 * bias


def select_hardware(workload, telemetry, hw):

    cpu_score = compute_cpu_score(workload, telemetry)

    if not hw.get("gpu_available"):
        return "cpu", "No GPU detected", None, cpu_score

    gpu_score = compute_gpu_score(workload, hw)

    if gpu_score > cpu_score:
        return "gpu", f"GPU score higher ({gpu_score:.2f} > {cpu_score:.2f})", gpu_score, cpu_score

    return "cpu", f"CPU preferred ({cpu_score:.2f} >= {gpu_score:.2f})", gpu_score, cpu_score
