import pandas as pd
from datetime import datetime
import os

LOG_FILE = "logs/benchmark_history.csv"


def read_history_csv(path=None):
    """Read benchmark history CSV; skip malformed lines (e.g. mixed schema)."""
    p = path or LOG_FILE
    if not os.path.exists(p):
        return pd.DataFrame()
    try:
        return pd.read_csv(p, on_bad_lines="skip")
    except TypeError:
        return pd.read_csv(p, error_bad_lines=False)


# Fixed column order so CSV rows always have same field count (avoids parse errors)
CANONICAL_COLUMNS = [
    "model", "threads", "batch", "latency_sec", "tokens_per_sec", "timestamp",
    "backend", "ttft_sec", "cpu_percent", "ram_used_percent",
    "gpu_util_percent", "vram_used_mb", "vram_total_mb",
]

def log_run(data):
    data = dict(data)
    data["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    row = {}
    for col in CANONICAL_COLUMNS:
        if col in data and data[col] is not None:
            row[col] = data[col]
        elif col == "timestamp":
            row[col] = data.get("timestamp", "")
        else:
            row[col] = "" if col in ("backend", "model") else 0
    df = pd.DataFrame([row])
    df = df[CANONICAL_COLUMNS]
    if os.path.exists(LOG_FILE):
        df.to_csv(LOG_FILE, mode="a", header=False, index=False)
    else:
        os.makedirs(os.path.dirname(LOG_FILE) or ".", exist_ok=True)
        df.to_csv(LOG_FILE, index=False)
