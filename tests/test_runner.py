import stat
import sys
import textwrap

import pytest

from llamapilot.config import Settings
from llamapilot.runner import (
    InferenceConfig,
    InferenceError,
    LlamaCppRunner,
    SimulatedRunner,
    make_runner,
    parse_prompt_eval_sec,
    parse_tokens_per_sec,
)

NEW_STYLE = "...\n[ Prompt: 812.3 t/s | Generation: 54.1 t/s ]\n"
PERF_STYLE = textwrap.dedent(
    """\
    llama_perf_context_print: prompt eval time =     123.45 ms /    10 tokens (   12.35 ms per token,    81.00 tokens per second)
    llama_perf_context_print:        eval time =    2345.67 ms /   127 runs   (   18.47 ms per token,    54.14 tokens per second)
    """
)


def test_parse_generation_speed_new_format():
    assert parse_tokens_per_sec(NEW_STYLE) == 54.1


def test_parse_generation_speed_perf_format_ignores_prompt_eval():
    assert parse_tokens_per_sec(PERF_STYLE) == 54.14
    assert parse_prompt_eval_sec(PERF_STYLE) == pytest.approx(0.12345)


def test_parse_returns_none_when_missing():
    assert parse_tokens_per_sec("nothing here") is None
    assert parse_prompt_eval_sec("nothing here") is None


def test_build_command_offloads_layers_only_on_gpu():
    runner = LlamaCppRunner(Settings(llama_cli="llama-cli", gpu_layers=33))
    cpu_cmd = runner.build_command("hi", InferenceConfig(4, 32, "m.gguf", "cpu"))
    gpu_cmd = runner.build_command("hi", InferenceConfig(4, 32, "m.gguf", "gpu"))
    assert cpu_cmd[cpu_cmd.index("-ngl") + 1] == "0"
    assert gpu_cmd[gpu_cmd.index("-ngl") + 1] == "33"
    assert cpu_cmd[cpu_cmd.index("-t") + 1] == "4"
    assert cpu_cmd[cpu_cmd.index("-b") + 1] == "32"


def test_build_command_requires_model():
    with pytest.raises(InferenceError, match="No model configured"):
        LlamaCppRunner(Settings()).build_command("hi", InferenceConfig(4, 32))


def test_missing_binary_raises_helpful_error():
    runner = LlamaCppRunner(Settings(llama_cli="/nonexistent/llama-cli"))
    with pytest.raises(InferenceError, match="not found"):
        runner.run("hi", InferenceConfig(4, 32, "m.gguf"))


@pytest.fixture
def fake_cli(tmp_path):
    """A stand-in llama-cli that prints tokens to stdout and perf stats to stderr."""
    script = tmp_path / "fake-llama-cli"
    script.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "if '--fail' in sys.argv:\n"
        "    sys.stderr.write('CUDA error: out of memory\\n'); sys.exit(3)\n"
        "sys.stdout.write('Hello from the fake model'); sys.stdout.flush()\n"
        f"sys.stderr.write({PERF_STYLE!r})\n"
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return str(script)


@pytest.mark.skipif(sys.platform == "win32", reason="shebang scripts")
def test_llama_cpp_runner_end_to_end(fake_cli):
    runner = LlamaCppRunner(Settings(llama_cli=fake_cli, extra_args=()))
    result = runner.run("hi", InferenceConfig(2, 16, "m.gguf"))
    assert result.output == "Hello from the fake model"
    assert result.tokens_per_sec == 54.14
    assert result.ttft_sec == pytest.approx(0.123, abs=1e-3)
    assert result.latency_sec > 0


@pytest.mark.skipif(sys.platform == "win32", reason="shebang scripts")
def test_llama_cpp_runner_nonzero_exit(fake_cli):
    runner = LlamaCppRunner(Settings(llama_cli=fake_cli, extra_args=("--fail",)))
    with pytest.raises(InferenceError, match="out of memory"):
        runner.run("hi", InferenceConfig(2, 16, "m.gguf"))


def test_simulated_runner_tradeoffs(sim_runner, base_config):
    cpu = sim_runner.expected_tokens_per_sec(base_config)
    gpu = sim_runner.expected_tokens_per_sec(base_config.with_(backend="gpu"))
    q8 = sim_runner.expected_tokens_per_sec(base_config.with_(model_path="m.Q8_0.gguf"))
    oversubscribed = sim_runner.expected_tokens_per_sec(base_config.with_(threads=32))
    peak = sim_runner.expected_tokens_per_sec(base_config.with_(threads=8))
    assert gpu > cpu > q8
    assert peak > oversubscribed


def test_simulated_runner_result_is_consistent(sim_runner, base_config):
    result = sim_runner.run("Explain GPUs simply.", base_config)
    assert result.tokens_per_sec > 0
    assert result.latency_sec > result.ttft_sec > 0


def test_make_runner_selects_implementation():
    assert isinstance(make_runner(Settings(runner="simulated")), SimulatedRunner)
    assert isinstance(make_runner(Settings()), LlamaCppRunner)
