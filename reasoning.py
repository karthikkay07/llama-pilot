def generate_reasoning(workload, mode, telemetry):

    reasons = []

    reasons.append(f"Workload classified as: {workload}")
    reasons.append(f"Optimization mode selected: {mode}")

    if telemetry["cpu_percent"] > 80:
        reasons.append("High CPU usage detected -> conservative tuning")

    if telemetry["ram_used_percent"] > 80:
        reasons.append("High RAM pressure -> reduced batch")

    return reasons
