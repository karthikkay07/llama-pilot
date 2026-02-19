def adjust_for_system_pressure(config, telemetry):

    new_config = config.copy()

    # CPU pressure
    if telemetry["cpu_percent"] > 85:
        new_config["threads"] = max(1, config["threads"] - 2)

    # RAM pressure
    if telemetry["ram_used_percent"] > 85:
        new_config["batch"] = max(8, config["batch"] // 2)

    return new_config
