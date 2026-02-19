def recommend_config(metrics, mode="balanced"):
    latency = metrics["latency_sec"]
    tokens_sec = metrics["tokens_per_sec"]
    ram_used = metrics["ram_used_percent"]

    recommendation = {
        "threads": metrics["threads"],
        "batch": metrics["batch"],
        "model": metrics["model"]
    }

    if mode == "latency":
        if latency > 4:
            recommendation["batch"] = 16

    elif mode == "throughput":
        if tokens_sec < 40:
            recommendation["batch"] = 16
            recommendation["threads"] = min(metrics["threads"] + 2, 12)

    else:  # balanced
        if latency > 5:
            recommendation["batch"] = max(16, metrics["batch"] // 2)

        if ram_used > 85:
            recommendation["model"] = "Q4_K_M"

    return recommendation
