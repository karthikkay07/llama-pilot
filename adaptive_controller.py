from load_monitor import analyze_load
from switch_policy import decide_switch
from cooldown_manager import can_switch, record_switch

# Demo-friendly thresholds for adjust_for_system_pressure
LATENCY_SPIKE_SEC = 5.0
CPU_PRESSURE_PCT = 80
RAM_PRESSURE_PCT = 80
GPU_IDLE_PCT = 45
HEALTHY_CPU_PCT = 75
HEALTHY_RAM_PCT = 75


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


def adjust_for_system_pressure(config, telemetry, metrics=None):
    new_config = config.copy()

    # Latency spike: reduce batch so demos show "real infra" behaviour clearly.
    if metrics is not None:
        latency = metrics.get("latency_sec")
        if latency is not None and latency > LATENCY_SPIKE_SEC:
            new_config["batch"] = max(8, new_config["batch"] // 2)

    # CPU pressure
    if telemetry["cpu_percent"] > CPU_PRESSURE_PCT:
        new_config["threads"] = max(1, new_config["threads"] - 2)

    # RAM pressure
    if telemetry["ram_used_percent"] > RAM_PRESSURE_PCT:
        new_config["batch"] = max(8, new_config["batch"] // 2)

    # GPU idle: increase batch when GPU under-utilised and system healthy (demo-friendly).
    gpu = telemetry.get("gpu") or {}
    gpu_util = gpu.get("gpu_util_percent")
    if (
        gpu_util is not None
        and gpu_util < GPU_IDLE_PCT
        and telemetry["cpu_percent"] < HEALTHY_CPU_PCT
        and telemetry["ram_used_percent"] < HEALTHY_RAM_PCT
    ):
        new_config["batch"] = min(512, int(new_config["batch"] * 1.5))

    return new_config
