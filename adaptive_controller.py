from load_monitor import analyze_load
from switch_policy import decide_switch
from cooldown_manager import can_switch, record_switch


def get_adaptive_backend(current_backend, telemetry, workload):
    """
    Agent loop: analyze load, decide switch, apply cooldown.
    Returns (effective_backend, reason).
    """
    load = analyze_load(telemetry)
    new_backend, reason = decide_switch(current_backend, load, workload)

    if new_backend != current_backend:
        if can_switch():
            record_switch()
            return new_backend, reason
        return current_backend, "{} (cooldown active)".format(reason)

    return current_backend, reason


def adjust_for_system_pressure(config, telemetry):

    new_config = config.copy()

    # CPU pressure
    if telemetry["cpu_percent"] > 85:
        new_config["threads"] = max(1, config["threads"] - 2)

    # RAM pressure
    if telemetry["ram_used_percent"] > 85:
        new_config["batch"] = max(8, config["batch"] // 2)

    return new_config
