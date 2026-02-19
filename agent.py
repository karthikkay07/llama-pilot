from history_analyzer import get_best_historical_config

def recommend_config(metrics, mode="balanced"):

    historical_best = get_best_historical_config()

    if historical_best:
        print("Using historical best config")

        result = {
            "threads": historical_best["threads"],
            "batch": historical_best["batch"],
            "model": historical_best["model"]
        }
        if "model_path" in metrics:
            result["model_path"] = metrics["model_path"]
        return result

    # ---- Fallback logic (existing rules) ----
    latency = metrics["latency_sec"]
    tokens_sec = metrics["tokens_per_sec"]

    if latency > 5:
        return {**metrics, "batch": 16}

    if tokens_sec < 30:
        return {**metrics, "threads": metrics["threads"] + 2}

    return metrics
