# Demo-friendly thresholds: visible reactions without needing extreme load
LATENCY_SPIKE_SEC = 5.0   # reduce batch when latency exceeds this (demos show this often)
CPU_PRESSURE_PCT = 80    # back off threads above this
RAM_PRESSURE_PCT = 80    # shrink batch above this
GPU_IDLE_PCT = 45        # consider GPU "idle" below this; increase batch when healthy
HEALTHY_CPU_PCT = 75     # must be below this to allow batch increase
HEALTHY_RAM_PCT = 75     # must be below this to allow batch increase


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
    gpu = telemetry.get("gpu")
    gpu_util = gpu.get("gpu_util_percent") if gpu else None
    if (
        gpu_util is not None
        and gpu_util < GPU_IDLE_PCT
        and telemetry["cpu_percent"] < HEALTHY_CPU_PCT
        and telemetry["ram_used_percent"] < HEALTHY_RAM_PCT
    ):
        new_config["batch"] = min(512, int(new_config["batch"] * 1.5))

    return new_config
