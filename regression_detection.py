import pandas as pd
import os

LOG_FILE = "logs/benchmark_history.csv"

def detect_regression(current_metrics, threshold=0.7):

    if not os.path.exists(LOG_FILE):
        return "No history available"

    df = pd.read_csv(LOG_FILE)

    historical_avg = df["tokens_per_sec"].mean()

    if current_metrics["tokens_per_sec"] < historical_avg * threshold:
        return "Regression detected"

    return "Performance normal"
