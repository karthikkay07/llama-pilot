def recommend_config(metrics, mode="balanced"):
    latency = metrics["latency_sec"]
    tokens_sec = metrics["tokens_per_sec"]

    new_config = metrics.copy()

    if mode == "latency":
        if latency > 4:
            new_config["batch"] = 16

    elif mode == "throughput":
        if tokens_sec < 40:
            new_config["threads"] = min(metrics["threads"] + 2, 12)
            new_config["batch"] = 16

    else:  # balanced
        if latency > 5:
            new_config["batch"] = max(16, metrics["batch"] // 2)

        if tokens_sec < 30:
            new_config["threads"] = min(metrics["threads"] + 2, 12)

    result = {
        "threads": new_config["threads"],
        "batch": new_config["batch"],
        "model": new_config["model"]
    }
    
    if "model_path" in new_config:
        result["model_path"] = new_config["model_path"]
    
    return result
