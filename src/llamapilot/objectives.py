"""Workload classification and the multi-objective score optimisers maximise.

``score = w_throughput * tokens/s - w_latency * latency_s - w_memory * ram_%``
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

WORKLOADS = ("latency_sensitive", "balanced", "throughput_sensitive")
MODES = ("balanced", "latency", "throughput", "memory")
GOALS = ("balanced", "minimize_latency", "maximize_throughput", "minimize_ram")
PRIORITIES = ("medium", "high", "low")

Weights = dict[str, float]

MODE_WEIGHTS: dict[str, Weights] = {
    "balanced": {"throughput": 1.0, "latency": 1.0, "memory": 1.0},
    "latency": {"throughput": 1.0, "latency": 2.0, "memory": 0.5},
    "throughput": {"throughput": 2.0, "latency": 0.5, "memory": 0.5},
    "memory": {"throughput": 1.0, "latency": 0.5, "memory": 2.0},
}

GOAL_TO_MODE = {
    "balanced": "balanced",
    "minimize_latency": "latency",
    "maximize_throughput": "throughput",
    "minimize_ram": "memory",
}

PRIORITY_SCALE = {"high": 1.5, "medium": 1.0, "low": 0.7}


def classify_workload(prompt: str) -> str:
    """Short prompts are interactive (latency); long ones are batch (throughput)."""
    words = len(prompt.split())
    if words < 20:
        return "latency_sensitive"
    if words < 80:
        return "balanced"
    return "throughput_sensitive"


def workload_to_mode(workload: str) -> str:
    return {"latency_sensitive": "latency", "throughput_sensitive": "throughput"}.get(workload, "balanced")


def mode_for_prompt(prompt: str) -> str:
    return workload_to_mode(classify_workload(prompt))


def get_weights(mode: str) -> Weights:
    return dict(MODE_WEIGHTS.get(mode, MODE_WEIGHTS["balanced"]))


def weights_for_goal(goal: str = "balanced", priority: str = "medium") -> Weights:
    weights = get_weights(GOAL_TO_MODE.get(goal, "balanced"))
    scale = PRIORITY_SCALE.get(priority, 1.0)
    return {k: v * scale for k, v in weights.items()}


def compute_score(metrics: Mapping[str, Any], weights: Mapping[str, float]) -> float:
    """Higher is better. Missing throughput (failed parse) counts as zero."""
    tps = metrics.get("tokens_per_sec") or 0.0
    latency = metrics.get("latency_sec") or 0.0
    ram = metrics.get("ram_used_percent") or 0.0
    return weights["throughput"] * tps - weights["latency"] * latency - weights["memory"] * ram
