def estimate_gpu_affinity(workload):

    if workload == "throughput_sensitive":
        return 0.9

    if workload == "balanced":
        return 0.5

    return 0.2  # latency_sensitive


def gpu_idle_factor(gpu_util):

    if gpu_util is None:
        return 0

    return max(0, 1 - gpu_util / 100)


def vram_pressure(vram_used, vram_total):

    if not vram_total:
        return 1

    return vram_used / vram_total
