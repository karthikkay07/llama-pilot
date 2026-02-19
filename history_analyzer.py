import pandas as pd
import os

LOG_FILE = "logs/benchmark_history.csv"

def get_best_historical_config():

    if not os.path.exists(LOG_FILE):
        return None

    df = pd.read_csv(LOG_FILE)

    if df.empty:
        return None

    best = df.loc[df["tokens_per_sec"].idxmax()]

    return {
        "threads": int(best["threads"]),
        "batch": int(best["batch"]),
        "model": best["model"]
    }
