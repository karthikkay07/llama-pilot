from history_analyzer import get_best_historical_config
from workload_classifier import classify_workload
from workload_strategy import map_workload_to_mode


def recommend_config(metrics, mode="balanced"):

    prompt = metrics.get("prompt", "")
    workload = classify_workload(prompt)
    derived_mode = map_workload_to_mode(workload)

    print(f"Workload detected: {workload}")
    print(f"Optimization mode: {derived_mode}")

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

    # Workload-aware adaptive logic
    if derived_mode == "latency":
        return {**metrics, "batch": 16}

    elif derived_mode == "throughput":
        threads = metrics.get("threads", 10)
        return {**metrics, "threads": min(threads + 2, 12)}

    # Fallback: rule-based
    latency = metrics.get("latency_sec")
    tokens_sec = metrics.get("tokens_per_sec")
    if latency is not None and latency > 5:
        return {**metrics, "batch": 16}
    if tokens_sec is not None and tokens_sec < 30:
        threads = metrics.get("threads", 10)
        return {**metrics, "threads": min(threads + 2, 12)}

    return metrics
