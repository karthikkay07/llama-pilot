from regression_detection import detect_regression

_LAST_TELEMETRY = None
_LAST_HARDWARE = None


def check_telemetry_drift(telemetry, threshold_cpu=15, threshold_ram=15):
    """Returns (drifted: bool, message)."""
    global _LAST_TELEMETRY
    if _LAST_TELEMETRY is None:
        _LAST_TELEMETRY = {"cpu_percent": telemetry.get("cpu_percent"), "ram_used_percent": telemetry.get("ram_used_percent")}
        return False, None
    drifted = False
    msg_parts = []
    cpu_old, cpu_new = _LAST_TELEMETRY.get("cpu_percent"), telemetry.get("cpu_percent")
    if cpu_old is not None and cpu_new is not None and abs(cpu_new - cpu_old) > threshold_cpu:
        drifted = True
        msg_parts.append("CPU load drift")
    ram_old, ram_new = _LAST_TELEMETRY.get("ram_used_percent"), telemetry.get("ram_used_percent")
    if ram_old is not None and ram_new is not None and abs(ram_new - ram_old) > threshold_ram:
        drifted = True
        msg_parts.append("RAM pressure drift")
    _LAST_TELEMETRY = {"cpu_percent": cpu_new, "ram_used_percent": ram_new}
    return drifted, "Telemetry drift: " + ", ".join(msg_parts) if msg_parts else None


def check_regression(current_metrics):
    """Returns (regressed: bool, message)."""
    status = detect_regression(current_metrics)
    if "Regression" in status:
        return True, "Latency regression detected -> Re-optimizing..."
    return False, None


def check_hardware_change(hw):
    """Returns (changed: bool, message)."""
    global _LAST_HARDWARE
    key = (hw.get("gpu_available"), hw.get("vram_total"))
    if _LAST_HARDWARE is None:
        _LAST_HARDWARE = key
        return False, None
    changed = _LAST_HARDWARE != key
    _LAST_HARDWARE = key
    return changed, "Hardware change detected -> Re-optimizing..." if changed else None


def should_reoptimize(telemetry, hw, current_metrics):
    """
    Agent reacts to telemetry drift, regression, hardware change.
    Returns (should_reoptimize: bool, message: str or None).
    """
    drifted, drift_msg = check_telemetry_drift(telemetry)
    if drifted and drift_msg:
        return True, drift_msg
    regressed, reg_msg = check_regression(current_metrics or {})
    if regressed and reg_msg:
        return True, reg_msg
    hw_changed, hw_msg = check_hardware_change(hw)
    if hw_changed and hw_msg:
        return True, hw_msg
    return False, None
