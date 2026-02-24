import pandas as pd
import os

LOG_FILE = "logs/benchmark_history.csv"

def detect_regression(current_metrics, threshold=0.7):

    if not os.path.exists(LOG_FILE):
        return "No history available"

    df = pd.read_csv(LOG_FILE)

    historical_avg = df["tokens_per_sec"].mean()

    tokens_sec = current_metrics.get("tokens_per_sec")
    if tokens_sec is None:
        return "Performance normal"

    if tokens_sec < historical_avg * threshold:
        return "Regression detected"

    return "Performance normal"
