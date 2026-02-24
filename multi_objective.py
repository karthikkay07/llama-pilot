from objective_function import compute_score
from strategy import get_weights


def multi_objective_score(metrics, mode="balanced"):
    """
    Optimises across latency, tokens/sec, RAM pressure instead of single metric.
    metrics: {"latency_sec", "tokens_per_sec", "ram_used_percent", ...}
    """
    weights = get_weights(mode)
    return compute_score(metrics, weights)


def objectives_from_metrics(metrics):
    """Return dict of individual objectives for display."""
    return {
        "latency_sec": metrics.get("latency_sec"),
        "tokens_per_sec": metrics.get("tokens_per_sec"),
        "ram_used_percent": metrics.get("ram_used_percent"),
    }
