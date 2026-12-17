"""Meta-learner: predicts latency and throughput for a config before running it.

Trained on the run history, it lets the local-search optimiser skip configs
that are predicted to be worse than the current best.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.ensemble import RandomForestRegressor

MIN_SAMPLES = 5
FEATURES = ["threads", "batch"]


@dataclass(frozen=True)
class Prediction:
    latency_sec: float | None
    tokens_per_sec: float | None


class PerformancePredictor:
    def __init__(self, random_state: int = 0):
        self._throughput = RandomForestRegressor(n_estimators=100, random_state=random_state)
        self._latency = RandomForestRegressor(n_estimators=100, random_state=random_state)
        self.trained = False
        self.n_samples = 0

    def fit(self, history: pd.DataFrame) -> PerformancePredictor:
        """Train on a history frame; silently stays untrained with too little data."""
        needed = [*FEATURES, "tokens_per_sec", "latency_sec"]
        if history.empty or not set(needed) <= set(history.columns):
            return self
        df = history[needed].apply(pd.to_numeric, errors="coerce").dropna()
        if len(df) < MIN_SAMPLES:
            return self
        X = df[FEATURES].to_numpy()
        self._throughput.fit(X, df["tokens_per_sec"].to_numpy())
        self._latency.fit(X, df["latency_sec"].to_numpy())
        self.trained = True
        self.n_samples = len(df)
        return self

    def predict(self, threads: int, batch: int) -> Prediction:
        if not self.trained:
            return Prediction(None, None)
        X = [[threads, batch]]
        return Prediction(
            latency_sec=float(self._latency.predict(X)[0]),
            tokens_per_sec=float(self._throughput.predict(X)[0]),
        )
