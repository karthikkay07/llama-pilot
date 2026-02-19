def compute_score(metrics, weights):
    return (
        weights["throughput"] * metrics["tokens_per_sec"]
        - weights["latency"] * metrics["latency_sec"]
        - weights["memory"] * metrics["ram_used_percent"]
    )
