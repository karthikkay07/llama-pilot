import pandas as pd
import os
from sklearn.ensemble import RandomForestRegressor

LOG_FILE = "logs/benchmark_history.csv"


class MetaLearner:

    def __init__(self):
        self.model = RandomForestRegressor()
        self.trained = False

    def train(self):
        if not os.path.exists(LOG_FILE):
            return

        df = pd.read_csv(LOG_FILE)

        if len(df) < 5:
            return

        X = df[["threads", "batch"]]
        y = df["tokens_per_sec"]

        self.model.fit(X, y)
        self.trained = True

    def predict(self, threads, batch):
        if not self.trained:
            return None

        return self.model.predict([[threads, batch]])[0]
