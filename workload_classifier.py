def classify_workload(prompt: str):

    words = len(prompt.split())

    if words < 20:
        return "latency_sensitive"

    elif words < 80:
        return "balanced"

    return "throughput_sensitive"
