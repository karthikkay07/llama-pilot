import os
import json
from datetime import datetime

LOG_FILE = "logs/decision_trail.jsonl"


def log_decision_trail(workload, telemetry_snapshot, gpu_score, cpu_score, choice, reason):

    os.makedirs(os.path.dirname(LOG_FILE) or ".", exist_ok=True)

    entry = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "workload": workload,
        "telemetry": {
            "cpu_percent": telemetry_snapshot.get("cpu_percent"),
            "ram_used_percent": telemetry_snapshot.get("ram_used_percent"),
            "gpu_available": telemetry_snapshot.get("gpu") is not None,
        },
        "gpu_score": gpu_score,
        "cpu_score": cpu_score,
        "decision": choice,
        "reason": reason,
    }

    with open(LOG_FILE, "a") as f:
        f.write(json.dumps(entry) + "\n")
