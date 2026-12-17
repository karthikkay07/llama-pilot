"""Inference runners.

A runner turns ``(prompt, InferenceConfig)`` into an :class:`InferenceResult`.
Two implementations ship with llamapilot:

* :class:`LlamaCppRunner` shells out to a local ``llama-cli`` build.
* :class:`SimulatedRunner` produces plausible synthetic metrics so the
  optimisers, CLI and dashboard can be explored without a model or GPU.
"""

from __future__ import annotations

import math
import os
import random
import re
import subprocess
import threading
import time
from dataclasses import dataclass, replace
from typing import Protocol

from llamapilot.config import Settings

Backend = str  # "cpu" | "gpu"


@dataclass(frozen=True)
class InferenceConfig:
    threads: int
    batch: int
    model_path: str | None = None
    backend: Backend = "cpu"

    def with_(self, **changes: object) -> InferenceConfig:
        return replace(self, **changes)  # type: ignore[arg-type]

    def as_dict(self) -> dict[str, object]:
        return {
            "threads": self.threads,
            "batch": self.batch,
            "backend": self.backend,
            "model_path": self.model_path,
        }


@dataclass(frozen=True)
class InferenceResult:
    latency_sec: float
    tokens_per_sec: float | None
    ttft_sec: float | None
    output: str = ""


class InferenceError(RuntimeError):
    """Raised when an inference run fails; the message is fed to recovery."""


class Runner(Protocol):
    def run(self, prompt: str, config: InferenceConfig) -> InferenceResult: ...


# --------------------------------------------------------------------------
# llama.cpp output parsing
# --------------------------------------------------------------------------
# Newer llama-cli:  "[ Prompt: 812.3 t/s | Generation: 54.1 t/s ]"
_GENERATION_RE = re.compile(r"Generation:\s+([\d.]+)\s+t/s")
# llama_perf_context_print: "       eval time = 2345.67 ms / 127 runs ( ... , 54.14 tokens per second)"
_EVAL_RE = re.compile(r"(?<!prompt )eval time\s*=.*?([\d.]+)\s+tokens per second")
# llama_perf_context_print: "prompt eval time = 123.45 ms / 10 tokens ..."
_PROMPT_EVAL_RE = re.compile(r"prompt eval time\s*=\s*([\d.]+)\s*ms")


def parse_tokens_per_sec(output: str) -> float | None:
    for pattern in (_GENERATION_RE, _EVAL_RE):
        match = pattern.search(output)
        if match:
            return float(match.group(1))
    return None


def parse_prompt_eval_sec(output: str) -> float | None:
    match = _PROMPT_EVAL_RE.search(output)
    return float(match.group(1)) / 1000 if match else None


class LlamaCppRunner:
    """Runs ``llama-cli`` as a subprocess and measures it."""

    def __init__(self, settings: Settings):
        self.settings = settings

    def build_command(self, prompt: str, config: InferenceConfig) -> list[str]:
        if not config.model_path:
            raise InferenceError(
                "No model configured. Pass --model PATH, set LLAMAPILOT_MODEL, "
                "or add [models] to llamapilot.toml."
            )
        gpu_layers = self.settings.gpu_layers if config.backend == "gpu" else 0
        return [
            self.settings.llama_cli,
            "-m", config.model_path,
            "-p", prompt,
            "-t", str(config.threads),
            "-b", str(config.batch),
            "-n", str(self.settings.n_predict),
            "-ngl", str(gpu_layers),
            *self.settings.extra_args,
        ]  # fmt: skip

    def run(self, prompt: str, config: InferenceConfig) -> InferenceResult:
        cmd = self.build_command(prompt, config)
        start = time.perf_counter()
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except FileNotFoundError as exc:
            raise InferenceError(
                f"llama-cli not found at {self.settings.llama_cli!r}. Set "
                "LLAMAPILOT_LLAMA_CLI, or try --runner simulated."
            ) from exc

        assert proc.stdout is not None and proc.stderr is not None
        stderr_pipe = proc.stderr
        stderr_chunks: list[bytes] = []
        drain = threading.Thread(target=lambda: stderr_chunks.append(stderr_pipe.read()))
        drain.start()
        timed_out = threading.Event()

        def _kill() -> None:
            timed_out.set()
            proc.kill()

        watchdog = threading.Timer(self.settings.timeout_sec, _kill)
        watchdog.start()

        first_token_at: float | None = None
        stdout_chunks: list[bytes] = []
        try:
            fd = proc.stdout.fileno()
            while chunk := os.read(fd, 4096):
                if first_token_at is None and chunk.strip():
                    first_token_at = time.perf_counter()
                stdout_chunks.append(chunk)
            proc.wait()
        finally:
            watchdog.cancel()
            drain.join()

        latency = time.perf_counter() - start
        stdout = b"".join(stdout_chunks).decode(errors="replace")
        stderr = b"".join(stderr_chunks).decode(errors="replace")

        if timed_out.is_set():
            raise InferenceError(f"llama-cli timed out after {self.settings.timeout_sec}s")
        if proc.returncode != 0:
            tail = "\n".join(stderr.strip().splitlines()[-5:])
            raise InferenceError(f"llama-cli exited with {proc.returncode}: {tail}")

        combined = stdout + "\n" + stderr
        ttft = parse_prompt_eval_sec(combined)
        if ttft is None and first_token_at is not None:
            ttft = first_token_at - start
        return InferenceResult(
            latency_sec=round(latency, 3),
            tokens_per_sec=parse_tokens_per_sec(combined),
            ttft_sec=None if ttft is None else round(ttft, 3),
            output=stdout,
        )


class SimulatedRunner:
    """Analytic stand-in for llama.cpp with realistic-looking trade-offs.

    * threads scale sub-linearly and degrade past the physical core count;
    * batch size speeds up prompt processing but large batches cost memory
      bandwidth;
    * the GPU backend is several times faster; 8-bit models are slower than
      4-bit ones.
    """

    def __init__(
        self,
        n_predict: int = 128,
        cores: int | None = None,
        seed: int | None = None,
        noise: float = 0.05,
    ):
        self.n_predict = n_predict
        self.cores = cores or max(2, (os.cpu_count() or 8) // 2)
        self.noise = noise
        self._rng = random.Random(seed)

    def expected_tokens_per_sec(self, config: InferenceConfig) -> float:
        t = max(1, config.threads)
        effective = min(t, self.cores) ** 0.75
        if t > self.cores:
            effective /= 1 + 0.15 * (t - self.cores)
        batch_factor = 1 + 0.15 * math.log2(max(8, min(config.batch, 256)) / 8)
        batch_factor /= 1 + max(0, config.batch - 256) / 512
        quant = 0.7 if config.model_path and "q8" in config.model_path.lower() else 1.0
        backend = 4.0 if config.backend == "gpu" else 1.0
        return 9.0 * effective * batch_factor * quant * backend

    def run(self, prompt: str, config: InferenceConfig) -> InferenceResult:
        jitter = 1 + self._rng.uniform(-self.noise, self.noise)
        tps = self.expected_tokens_per_sec(config) * jitter
        prompt_tokens = max(1, len(prompt.split()) * 4 // 3)
        prompt_speed = tps * 6 * (1 + math.log2(max(8, config.batch) / 8) / 3)
        ttft = 0.25 + prompt_tokens / prompt_speed
        latency = ttft + self.n_predict / tps
        return InferenceResult(
            latency_sec=round(latency, 3),
            tokens_per_sec=round(tps, 2),
            ttft_sec=round(ttft, 3),
            output=f"(simulated response to: {prompt[:60]!r})",
        )


def make_runner(settings: Settings) -> Runner:
    if settings.runner == "simulated":
        return SimulatedRunner(n_predict=settings.n_predict)
    return LlamaCppRunner(settings)
