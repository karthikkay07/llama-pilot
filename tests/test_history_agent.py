"""Run history, predictor and the agent layer."""

import pandas as pd

from conftest import make_gpu, make_telemetry
from llamapilot.agent import AutonomyMonitor, explain_hardware_decision, recommend_config
from llamapilot.hardware import select_hardware
from llamapilot.history import (
    DecisionTrail,
    RunHistory,
    is_degraded,
    is_regression,
    load_best_config,
    save_best_config,
)
from llamapilot.predictor import PerformancePredictor
from llamapilot.telemetry import detect_hardware


def _fill(history: RunHistory, n: int = 8) -> None:
    for i in range(n):
        history.append(
            {"model": "q4", "backend": "cpu", "threads": 2 + i, "batch": 16 * (i + 1),
             "latency_sec": 10 - i, "tokens_per_sec": 10 + 5 * i}
        )  # fmt: skip


def test_history_roundtrip_and_best(tmp_path):
    history = RunHistory(tmp_path / "runs" / "history.csv")
    assert history.read().empty
    assert history.best_config() is None
    _fill(history)
    df = history.read()
    assert len(df) == 8
    assert df["timestamp"].notna().all()
    best = history.best_config()
    assert best["threads"] == 9 and best["batch"] == 128 and best["model"] == "q4"
    assert history.mean_throughput() == 27.5


def test_regression_and_degradation():
    assert is_regression(10, 20)
    assert not is_regression(18, 20)
    assert not is_regression(None, 20)
    assert is_degraded(100, 80)
    assert not is_degraded(100, 90)
    assert not is_degraded(None, 90)


def test_decision_trail(tmp_path):
    trail = DecisionTrail(tmp_path / "trail.jsonl")
    t = make_telemetry()
    trail.record("balanced", t, select_hardware("balanced", t, detect_hardware(t)))
    entries = trail.read()
    assert len(entries) == 1 and entries[0]["decision"] == "cpu"


def test_best_config_file(tmp_path):
    path = tmp_path / "best.json"
    assert load_best_config(path) is None
    save_best_config(path, {"threads": 6, "batch": 64})
    assert load_best_config(path) == {"threads": 6, "batch": 64}


def test_predictor_needs_enough_data(tmp_path):
    assert not PerformancePredictor().fit(pd.DataFrame()).trained
    history = RunHistory(tmp_path / "h.csv")
    _fill(history, 3)
    assert not PerformancePredictor().fit(history.read()).trained
    assert PerformancePredictor().predict(4, 32).tokens_per_sec is None


def test_predictor_learns_trend(tmp_path):
    history = RunHistory(tmp_path / "h.csv")
    _fill(history)
    predictor = PerformancePredictor().fit(history.read())
    assert predictor.trained
    assert predictor.predict(9, 128).tokens_per_sec > predictor.predict(2, 16).tokens_per_sec


def test_recommend_latency_mode_reduces_batch():
    # Regression test carried over from the original suite.
    rec = recommend_config({"latency_sec": 6, "tokens_per_sec": 35, "threads": 10, "batch": 32})
    assert rec.batch <= 32
    assert rec.mode == "latency"


def test_recommend_throughput_mode_adds_threads():
    rec = recommend_config({"threads": 6, "batch": 64}, prompt="word " * 100, max_threads=12)
    assert rec.threads == 8


def test_recommend_explicit_mode_is_respected():
    rec = recommend_config({"threads": 4, "batch": 64, "tokens_per_sec": 10}, mode="balanced")
    assert rec.mode == "balanced" and rec.threads == 6


def test_recommend_prefers_historical_best():
    rec = recommend_config({"threads": 4, "batch": 64},
                           historical_best={"threads": 9, "batch": 128, "tokens_per_sec": 45})  # fmt: skip
    assert (rec.threads, rec.batch) == (9, 128)


def test_explain_mentions_choice():
    t = make_telemetry(gpu=make_gpu(util=10, used=6000, total=8000))
    hw = detect_hardware(t)
    lines = explain_hardware_decision(
        "throughput_sensitive", t, hw, select_hardware("throughput_sensitive", t, hw)
    )
    assert any("VRAM pressure medium" in line for line in lines)
    assert lines[-1].startswith("Selected")


def test_autonomy_monitor_triggers():
    monitor = AutonomyMonitor()
    hw = {"gpu_available": False, "vram_total": None}
    assert monitor.check(make_telemetry(cpu=10), hw) is None
    assert "drift" in monitor.check(make_telemetry(cpu=60), hw)
    assert "regression" in monitor.check(make_telemetry(cpu=60), hw, current_tps=5, baseline_tps=20)
    assert "Hardware change" in monitor.check(
        make_telemetry(cpu=60), {"gpu_available": True, "vram_total": 8000}
    )
