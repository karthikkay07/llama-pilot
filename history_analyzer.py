import pandas as pd
from logger import LOG_FILE, read_history_csv

def get_best_historical_config():
    df = read_history_csv()
    if df.empty or "tokens_per_sec" not in df.columns:
        return None
    tps = pd.to_numeric(df["tokens_per_sec"], errors="coerce")
    if tps.isna().all():
        return None
    best = df.loc[tps.idxmax()]

    return {
        "threads": int(best["threads"]),
        "batch": int(best["batch"]),
        "model": best.get("model", "Q4_K_M"),
    }
