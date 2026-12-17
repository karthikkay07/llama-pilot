"""Workload classification, objectives, hardware routing and runtime control."""

import pytest

from conftest import make_gpu, make_telemetry
from llamapilot.controller import adjust_for_pressure, classify_failure, suggest_recovery
from llamapilot.hardware import (
    BackendSwitcher,
    Cooldown,
    analyze_load,
    check_system_safety,
    select_hardware,
)
from llamapilot.objectives import (
    classify_workload,
    compute_score,
    get_weights,
    weights_for_goal,
    workload_to_mode,
)
from llamapilot.runner import InferenceConfig
from llamapilot.telemetry import apply_scenario, detect_hardware, parse_nvidia_smi


@pytest.mark.parametrize(
    ("words", "expected"),
    [(5, "latency_sensitive"), (40, "balanced"), (120, "throughput_sensitive")],
)
def test_classify_workload(words, expected):
    assert classify_workload("word " * words) == expected


def test_workload_to_mode():
    assert workload_to_mode("latency_sensitive") == "latency"
    assert workload_to_mode("throughput_sensitive") == "throughput"
    assert workload_to_mode("anything") == "balanced"


def test_compute_score_rewards_throughput_and_penalises_latency():
    w = get_weights("balanced")
    fast = compute_score({"tokens_per_sec": 50, "latency_sec": 2, "ram_used_percent": 50}, w)
    slow = compute_score({"tokens_per_sec": 20, "latency_sec": 6, "ram_used_percent": 50}, w)
    assert fast > slow


def test_compute_score_tolerates_missing_throughput():
    assert compute_score({"tokens_per_sec": None, "latency_sec": 1, "ram_used_percent": 0},
                         get_weights("balanced")) == -1  # fmt: skip


def test_goal_priority_scales_weights():
    assert weights_for_goal("minimize_latency", "high")["latency"] == 3.0
    assert weights_for_goal("maximize_throughput", "low")["throughput"] == pytest.approx(1.4)


def test_select_hardware_without_gpu():
    decision = select_hardware("throughput_sensitive", make_telemetry(), {"gpu_available": False})
    assert decision.choice == "cpu"
    assert decision.gpu_score is None


def test_select_hardware_prefers_idle_gpu_for_throughput():
    t = make_telemetry(cpu=80, gpu=make_gpu(util=5))
    decision = select_hardware("throughput_sensitive", t, detect_hardware(t))
    assert decision.choice == "gpu"
    assert decision.llama_backend == "cuda"


def test_select_hardware_prefers_cpu_for_latency_when_idle():
    t = make_telemetry(cpu=5, gpu=make_gpu(util=60))
    assert select_hardware("latency_sensitive", t, detect_hardware(t)).choice == "cpu"


def test_analyze_load_flags():
    load = analyze_load(make_telemetry(cpu=90, gpu=make_gpu(util=95, used=7500, total=8000)))
    assert load == {"cpu_high": True, "gpu_high": True, "vram_high": True}


def test_safety_levels():
    assert check_system_safety(make_telemetry()) == "Safe"
    assert check_system_safety(make_telemetry(cpu=99)) == "CPU SATURATION"
    assert check_system_safety(make_telemetry(ram=95)) == "RAM CRITICAL"


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_backend_switcher_respects_cooldown():
    clock = FakeClock()
    switcher = BackendSwitcher(Cooldown(seconds=20, clock=clock))
    busy_cpu = make_telemetry(cpu=95, gpu=make_gpu(util=10))
    busy_gpu = make_telemetry(cpu=10, gpu=make_gpu(util=99))

    assert switcher.evaluate("cpu", busy_cpu) == ("gpu", "CPU saturated, GPU available")
    backend, reason = switcher.evaluate("gpu", busy_gpu)
    assert backend == "gpu" and "cooldown" in reason
    clock.now += 21
    assert switcher.evaluate("gpu", busy_gpu)[0] == "cpu"


def test_switcher_never_routes_to_missing_gpu():
    switcher = BackendSwitcher()
    assert switcher.evaluate("cpu", make_telemetry(cpu=99))[0] == "cpu"


def test_adjust_for_pressure_backs_off_under_load():
    cfg = InferenceConfig(8, 64)
    new, reasons = adjust_for_pressure(cfg, make_telemetry(cpu=90, ram=90))
    assert (new.threads, new.batch) == (6, 32)
    assert len(reasons) == 2


def test_adjust_for_pressure_grows_batch_when_gpu_idle():
    new, _ = adjust_for_pressure(InferenceConfig(8, 64), make_telemetry(gpu=make_gpu(util=10)))
    assert new.batch == 96


def test_latency_spike_blocks_batch_growth():
    new, _ = adjust_for_pressure(
        InferenceConfig(8, 64), make_telemetry(gpu=make_gpu(util=10)), {"latency_sec": 9}
    )
    assert new.batch == 32


@pytest.mark.parametrize(
    ("message", "ram", "expected"),
    [
        ("CUDA error: out of memory", 10, "gpu_oom"),
        ("llama-cli timed out after 300s", 10, "timeout"),
        ("weird", 95, "ram_pressure"),
        ("weird", 10, "unknown"),
    ],
)
def test_classify_failure(message, ram, expected):
    assert classify_failure(message, make_telemetry(ram=ram)) == expected


def test_recovery_plans_apply():
    cfg = InferenceConfig(8, 64, backend="gpu")
    assert suggest_recovery("gpu_oom", cfg).apply(cfg).backend == "cpu"
    assert suggest_recovery("timeout", cfg).apply(cfg).batch == 32
    safer = suggest_recovery("ram_pressure", cfg).apply(cfg)
    assert (safer.threads, safer.batch) == (6, 32)
    assert suggest_recovery("unknown", cfg).apply(cfg) == cfg


def test_parse_nvidia_smi():
    gpu = parse_nvidia_smi("37, 2048, 8192, 61, NVIDIA RTX 4070, 550.54\n")
    assert gpu["gpu_util_percent"] == 37
    assert gpu["vram_total_mb"] == 8192
    assert gpu["name"] == "NVIDIA RTX 4070"
    assert parse_nvidia_smi("") is None


def test_apply_scenario_overlays_pressure():
    t = apply_scenario(make_telemetry(cpu=10, ram=10), "Production load")
    assert t["cpu_percent"] >= 92 and t["ram_used_percent"] >= 88
    assert apply_scenario(make_telemetry(), "Normal") == make_telemetry()
