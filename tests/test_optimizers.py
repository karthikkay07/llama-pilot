"""Optimisers and benchmarks, driven end-to-end by the simulated runner."""

from conftest import make_telemetry
from llamapilot.benchmarks import batch_sweep, check_stability, model_sweep, stress_test, thread_sweep
from llamapilot.objectives import get_weights
from llamapilot.optimizers import LocalSearchOptimizer, bayesian_optimize, neighbours
from llamapilot.runner import InferenceConfig, InferenceError


def test_neighbours_respect_bounds_and_pressure(base_config):
    calm = neighbours(base_config.with_(threads=2, batch=8), make_telemetry(), max_threads=4)
    assert {(c.threads, c.batch) for c in calm} == {(2, 8), (2, 16), (4, 8), (4, 16)}
    busy = neighbours(base_config, make_telemetry(cpu=90), max_threads=16)
    assert max(c.threads for c in busy) == base_config.threads
    assert max(c.batch for c in busy) == base_config.batch


def test_local_search_improves_on_baseline(sim_runner):
    trials = []
    opt = LocalSearchOptimizer(
        sim_runner, "Explain GPUs simply.", get_weights("throughput"),
        max_threads=8, max_iterations=10,
        telemetry_fn=lambda: make_telemetry(), on_trial=trials.append,
    )  # fmt: skip
    result = opt.run(InferenceConfig(threads=2, batch=16))
    assert result.best_score > result.trials[0].score
    assert result.best_config.threads > 2
    assert len(trials) == len(result.trials)
    assert result.stop_reason


def test_local_search_stops_when_unsafe(sim_runner):
    opt = LocalSearchOptimizer(sim_runner, "hi", get_weights("balanced"), max_threads=8,
                               telemetry_fn=lambda: make_telemetry(ram=99))  # fmt: skip
    result = opt.run(InferenceConfig(2, 16))
    assert len(result.trials) == 1
    assert "RAM CRITICAL" in result.stop_reason


def test_bayesian_finds_good_config(sim_runner):
    result = bayesian_optimize(sim_runner, "hi", get_weights("throughput"), InferenceConfig(1, 8),
                               n_trials=20, max_threads=16, seed=0)  # fmt: skip
    assert len(result.trials) == 20
    assert result.best_score == max(t.score for t in result.trials)
    # the simulator peaks at its 8 physical cores
    assert 5 <= result.best_config.threads <= 11


def test_sweeps(sim_runner, base_config):
    df = thread_sweep(sim_runner, "hi", base_config, [1, 2, 4])
    assert list(df["threads"]) == [1, 2, 4]
    assert df["tokens_per_sec"].is_monotonic_increasing
    assert list(batch_sweep(sim_runner, "hi", base_config, [16, 64])["batch"]) == [16, 64]
    models = model_sweep(sim_runner, "hi", base_config, {"q4": "a.Q4_K_M.gguf", "q8": "a.Q8_0.gguf"})
    assert list(models["model"]) == ["q4", "q8"]


def test_stability_checks():
    assert not check_stability([])["passed"]
    ok = [{"latency_sec": 2, "tokens_per_sec": 30}, {"latency_sec": 2.1, "tokens_per_sec": 29}]
    assert check_stability(ok)["message"] == "Stable"
    crashed = [*ok, {"latency_sec": None, "tokens_per_sec": None}]
    assert "crashes" in check_stability(crashed)["message"]
    noisy = [{"latency_sec": 1, "tokens_per_sec": 1}, {"latency_sec": 1, "tokens_per_sec": 100}]
    assert "high variance" in check_stability(noisy)["message"]


class FlakyRunner:
    def __init__(self, inner):
        self.inner, self.calls = inner, 0

    def run(self, prompt, config):
        self.calls += 1
        if self.calls == 2:
            raise InferenceError("boom")
        return self.inner.run(prompt, config)


def test_stress_test_records_errors_and_writes_report(sim_runner, base_config, tmp_path):
    report = stress_test(FlakyRunner(sim_runner), ["a", "b"], base_config, iterations=2,
                         telemetry_fn=lambda: make_telemetry())  # fmt: skip
    assert len(report.runs) == 4
    assert report.runs[1]["error"] == "boom"
    assert not report.stability["passed"]
    csv_path, json_path = report.write(tmp_path)
    assert csv_path.exists() and json_path.exists()
