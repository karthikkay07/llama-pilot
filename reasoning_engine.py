from hardware_detector import detect_hardware
from hardware_selector import select_hardware


def explain_decision(workload, telemetry, hw, hardware_choice):
    """
    Produces human-readable explanation for "Why this config?" panel.
    """
    lines = []

    lines.append(f"Workload classified as {workload}.")

    gpu = telemetry.get("gpu")
    if gpu is not None:
        util = gpu.get("gpu_util_percent")
        lines.append(f"GPU idle (util={util}%)." if util is not None else "GPU utilization unknown.")
        vram_used = hw.get("vram_used")
        vram_total = hw.get("vram_total")
        if vram_total and vram_total > 0:
            pct = int(100 * (vram_used or 0) / vram_total)
            lines.append(f"VRAM pressure {'low' if pct < 50 else 'medium' if pct < 80 else 'high'} ({pct}%).")
        else:
            lines.append("VRAM pressure unknown.")
    else:
        lines.append("No GPU available.")

    lines.append(f"Selected {hardware_choice.upper()} backend.")

    return "\n".join(lines)
