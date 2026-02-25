def decide_switch(current_backend, load, workload):
    """
    Decide whether to switch backend based on load and workload.
    Returns (new_backend, reason).
    """
    if current_backend == "gpu":
        if load["gpu_high"] or load["vram_high"]:
            return "cpu", "GPU overloaded"

    if current_backend == "cpu":
        if load["cpu_high"] and not load["gpu_high"]:
            return "gpu", "CPU saturated, GPU available"

    return current_backend, "No switch needed"
