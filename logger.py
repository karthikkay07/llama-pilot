import pandas as pd
from datetime import datetime
import os

LOG_FILE = "logs/benchmark_history.csv"

def log_run(data):
    data["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    df = pd.DataFrame([data])

    if os.path.exists(LOG_FILE):
        df.to_csv(LOG_FILE, mode='a', header=False, index=False)
    else:
        df.to_csv(LOG_FILE, index=False)
