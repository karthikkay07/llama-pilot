def suggest_recovery(failure_type, current_config, telemetry=None):
    """
    If inference fails: suggest fallback config or backend.
    failure_type: "gpu_oom" | "timeout" | "ram_pressure" | "unknown"
    Returns: {"action": "cpu_fallback"|"reduce_batch"|"safer_config"|None, "message": str, "config_overrides": dict}
    """
    telemetry = telemetry or {}
    overrides = {}

    if failure_type == "gpu_oom":
        return {
            "action": "cpu_fallback",
            "message": "GPU memory insufficient -> Switching to CPU backend",
            "config_overrides": {},
            "backend": "cpu",
        }

    if failure_type == "timeout":
        batch = current_config.get("batch", 32)
        new_batch = max(8, batch // 2)
        return {
            "action": "reduce_batch",
            "message": "Timeout -> Reduce batch",
            "config_overrides": {"batch": new_batch},
            "backend": None,
        }

    if failure_type == "ram_pressure":
        batch = current_config.get("batch", 32)
        threads = current_config.get("threads", 10)
        return {
            "action": "safer_config",
            "message": "RAM pressure -> Safer config",
            "config_overrides": {"batch": max(8, batch // 2), "threads": max(1, threads - 2)},
            "backend": None,
        }

    return {
        "action": None,
        "message": "Unknown failure; retry or reduce load.",
        "config_overrides": {},
        "backend": None,
    }


def classify_failure(exception_message, telemetry=None):
    """
    Map exception or stderr to failure_type for suggest_recovery.
    """
    msg = (exception_message or "").lower()
    if "oom" in msg or "out of memory" in msg or "cuda" in msg and "memory" in msg:
        return "gpu_oom"
    if "timeout" in msg or "timed out" in msg:
        return "timeout"
    telemetry = telemetry or {}
    if telemetry.get("ram_used_percent", 0) > 92:
        return "ram_pressure"
    return "unknown"
