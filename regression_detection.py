import pandas as pd
from logger import LOG_FILE, read_history_csv

def detect_regression(current_metrics, threshold=0.7):
    df = read_history_csv()
    if df.empty or "tokens_per_sec" not in df.columns:
        return "No history available"
    series = pd.to_numeric(df["tokens_per_sec"], errors="coerce").dropna()
    if series.empty:
        return "No history available"
    historical_avg = series.mean()

    tokens_sec = current_metrics.get("tokens_per_sec")
    if tokens_sec is None:
        return "Performance normal"

    if tokens_sec < historical_avg * threshold:
        return "Regression detected"

    return "Performance normal"
