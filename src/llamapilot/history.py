"""Persistent run history, hardware decision trail and best-config storage."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

COLUMNS = [
    "timestamp", "model", "backend", "threads", "batch",
    "latency_sec", "tokens_per_sec", "ttft_sec",
    "cpu_percent", "ram_used_percent",
    "gpu_util_percent", "vram_used_mb", "vram_total_mb",
]  # fmt: skip

NUMERIC = [c for c in COLUMNS if c not in ("timestamp", "model", "backend")]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class RunHistory:
    """Append-only CSV of inference runs with a fixed schema."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def append(self, record: Mapping[str, Any]) -> None:
        row = {col: record.get(col) for col in COLUMNS}
        row["timestamp"] = record.get("timestamp") or _now()
        frame = pd.DataFrame([row], columns=COLUMNS)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        exists = self.path.exists()
        frame.to_csv(self.path, mode="a" if exists else "w", header=not exists, index=False)

    def read(self) -> pd.DataFrame:
        if not self.path.exists():
            return pd.DataFrame(columns=COLUMNS)
        df = pd.read_csv(self.path, on_bad_lines="skip")
        for col in NUMERIC:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return df

    def best_config(self) -> dict[str, Any] | None:
        """Highest-throughput config seen so far."""
        df = self.read().dropna(subset=["tokens_per_sec", "threads", "batch"])
        if df.empty:
            return None
        best = df.loc[df["tokens_per_sec"].idxmax()]
        return {
            "threads": int(best["threads"]),
            "batch": int(best["batch"]),
            "model": None if pd.isna(best.get("model")) else best.get("model"),
            "tokens_per_sec": float(best["tokens_per_sec"]),
        }

    def mean_throughput(self) -> float | None:
        series = self.read()["tokens_per_sec"].dropna()
        return None if series.empty else float(series.mean())


def is_regression(current_tps: float | None, baseline_tps: float | None, threshold: float = 0.7) -> bool:
    """True when throughput fell below ``threshold`` × the historical mean."""
    if current_tps is None or not baseline_tps:
        return False
    return current_tps < baseline_tps * threshold


def is_degraded(baseline_tps: float | None, current_tps: float | None, max_drop: float = 0.15) -> bool:
    """True when throughput dropped more than ``max_drop`` versus a baseline run."""
    if baseline_tps is None or current_tps is None or baseline_tps <= 0:
        return False
    return (baseline_tps - current_tps) / baseline_tps > max_drop


class DecisionTrail:
    """JSONL audit log of every CPU/GPU routing decision."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def record(self, workload: str, telemetry: Mapping[str, Any], decision: Any) -> dict[str, Any]:
        entry = {
            "timestamp": _now(),
            "workload": workload,
            "telemetry": {
                "cpu_percent": telemetry.get("cpu_percent"),
                "ram_used_percent": telemetry.get("ram_used_percent"),
                "gpu_available": telemetry.get("gpu") is not None,
            },
            "cpu_score": decision.cpu_score,
            "gpu_score": decision.gpu_score,
            "decision": decision.choice,
            "reason": decision.reason,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        return entry

    def read(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        with self.path.open(encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]


def save_best_config(path: str | Path, config: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(config), indent=2) + "\n", encoding="utf-8")


def load_best_config(path: str | Path) -> dict[str, Any] | None:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
