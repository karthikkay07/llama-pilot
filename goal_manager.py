from strategy import get_weights

GOAL_TO_MODE = {
    "minimize_latency": "latency",
    "maximize_throughput": "throughput",
    "minimize_ram": "memory",
    "balanced": "balanced",
}


def get_goal_mode(goal_spec):
    """
    goal_spec: {"goal": "minimize_latency"|"maximize_throughput"|"minimize_ram"|"balanced", "priority": "high"|"medium"|"low"}
    Returns strategy mode so optimizer weights shift dynamically.
    """
    goal = (goal_spec or {}).get("goal", "balanced")
    return GOAL_TO_MODE.get(goal, "balanced")


def get_weights_for_goal(goal_spec):
    """Weights for optimizer based on explicit goal."""
    mode = get_goal_mode(goal_spec)
    weights = get_weights(mode)
    priority = (goal_spec or {}).get("priority", "medium")
    if priority == "high":
        scale = 1.5
    elif priority == "low":
        scale = 0.7
    else:
        scale = 1.0
    return {k: v * scale for k, v in weights.items()}
