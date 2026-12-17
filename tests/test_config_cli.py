"""Configuration loading and CLI smoke tests (simulated runner, isolated data dir)."""

import json
from pathlib import Path

import pytest

from llamapilot import cli
from llamapilot.config import Settings, load_settings


@pytest.fixture(autouse=True)
def fast_telemetry(monkeypatch):
    from conftest import make_telemetry

    monkeypatch.setattr(cli, "collect_telemetry", lambda *a, **k: make_telemetry())
    monkeypatch.setattr("llamapilot.optimizers.collect_telemetry", lambda *a, **k: make_telemetry())


def test_defaults_have_no_machine_specific_paths():
    s = load_settings(env={})
    assert s.llama_cli == "llama-cli"
    assert s.models == {}
    assert s.resolve_model() == ("default", None)


def test_toml_then_env_precedence(tmp_path):
    cfg = tmp_path / "llamapilot.toml"
    cfg.write_text(
        'llama_cli = "/opt/llama-cli"\nrunner = "simulated"\nn_predict = 64\n'
        'default_model = "q8"\n[models]\nq4 = "/m/a.Q4.gguf"\nq8 = "/m/a.Q8.gguf"\n'
    )
    s = load_settings(cfg, env={"LLAMAPILOT_N_PREDICT": "32", "LLAMAPILOT_DATA_DIR": str(tmp_path)})
    assert s.llama_cli == "/opt/llama-cli"
    assert s.n_predict == 32
    assert s.data_dir == tmp_path
    assert s.resolve_model() == ("q8", "/m/a.Q8.gguf")
    assert s.resolve_model("q4") == ("q4", "/m/a.Q4.gguf")
    assert s.resolve_model("/x/custom.gguf") == ("custom", "/x/custom.gguf")


def test_unknown_toml_key_is_rejected(tmp_path):
    cfg = tmp_path / "bad.toml"
    cfg.write_text('modle = "typo"\n')
    with pytest.raises(ValueError, match="modle"):
        load_settings(cfg, env={})


def test_invalid_runner_rejected():
    with pytest.raises(ValueError, match="runner"):
        load_settings(env={"LLAMAPILOT_RUNNER": "vllm"})


def test_with_overrides_ignores_none():
    s = Settings().with_overrides(runner=None, data_dir="~/x")
    assert s.runner == "llama.cpp"
    assert s.data_dir == Path("~/x").expanduser()


def _run(capsys, tmp_path, *args):
    code = cli.main([*args, "--runner", "simulated", "--data-dir", str(tmp_path), "--json"])
    return code, capsys.readouterr().out


def test_cli_run_logs_history(capsys, tmp_path):
    code, out = _run(capsys, tmp_path, "run", "-t", "4", "-b", "64")
    assert code == 0
    payload = json.loads(out)
    assert payload["backend"] == "cpu" and payload["tokens_per_sec"] > 0
    assert (tmp_path / "history.csv").exists()
    assert (tmp_path / "decision_trail.jsonl").exists()

    code, out = _run(capsys, tmp_path, "history")
    assert code == 0 and len(json.loads(out)["runs"]) == 1


def test_cli_optimize_saves_best(capsys, tmp_path):
    code, out = _run(capsys, tmp_path, "optimize", "-n", "5", "--seed", "1")
    assert code == 0
    saved = json.loads((tmp_path / "best_config.json").read_text())
    assert saved["trials"] == 5 == json.loads(out)["trials"]

    code, _ = _run(
        capsys, tmp_path, "optimize", "-s", "local", "--iterations", "2", "--goal", "minimize_latency"
    )
    assert code == 0


def test_cli_recommend_bench_stress(capsys, tmp_path):
    code, out = _run(capsys, tmp_path, "recommend")
    assert code == 0 and "recommendation" in json.loads(out)
    code, out = _run(capsys, tmp_path, "bench", "threads", "--values", "1,2")
    assert code == 0 and [r["threads"] for r in json.loads(out)] == [1, 2]
    code, out = _run(capsys, tmp_path, "bench", "models")
    assert code == 2
    code, out = _run(capsys, tmp_path, "stress", "-i", "1", "-p", "hello")
    assert code == 0 and json.loads(out)["runs"] == 1


def test_cli_reports_missing_llama_cli(capsys, tmp_path):
    code = cli.main(["run", "--llama-cli", "/nope/llama-cli", "-m", "x.gguf", "--data-dir", str(tmp_path)])
    assert code == 1
    assert "not found" in capsys.readouterr().err
