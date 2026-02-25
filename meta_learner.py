import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from logger import LOG_FILE, read_history_csv


class MetaLearner:

    def __init__(self):
        self.model = RandomForestRegressor()
        self.trained = False

    def train(self):
        df = read_history_csv()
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
