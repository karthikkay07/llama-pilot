def check_system_safety(telemetry):

    if telemetry["cpu_percent"] > 95:
        return "CPU SATURATION"

    if telemetry["ram_used_percent"] > 92:
        return "RAM CRITICAL"

    return "Safe"
