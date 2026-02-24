import os
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

LOG_FILE = "logs/benchmark_history.csv"


class Predictor:
    """
    Meta learner predicts expected latency and throughput BEFORE execution.
    Used for smarter search.
    """

    def __init__(self):
        self.throughput_model = RandomForestRegressor()
        self.latency_model = RandomForestRegressor()
        self.trained = False

    def train(self):
        if not os.path.exists(LOG_FILE):
            return
        df = pd.read_csv(LOG_FILE)
        if len(df) < 5:
            return
        X = df[["threads", "batch"]]
        if "tokens_per_sec" in df.columns:
            self.throughput_model.fit(X, df["tokens_per_sec"])
        if "latency_sec" in df.columns:
            self.latency_model.fit(X, df["latency_sec"])
        self.trained = True

    def predict(self, threads, batch):
        """
        Returns {"expected_latency": float or None, "expected_throughput": float or None}.
        """
        if not self.trained:
            return {"expected_latency": None, "expected_throughput": None}
        X = [[threads, batch]]
        lat = None
        try:
            lat = float(self.latency_model.predict(X)[0])
        except Exception:
            pass
        thr = None
        try:
            thr = float(self.throughput_model.predict(X)[0])
        except Exception:
            pass
        return {"expected_latency": lat, "expected_throughput": thr}


_default_predictor = None


def get_predictor():
    global _default_predictor
    if _default_predictor is None:
        _default_predictor = Predictor()
        _default_predictor.train()
    return _default_predictor
