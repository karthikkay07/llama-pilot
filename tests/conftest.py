from __future__ import annotations

import pytest

from llamapilot.runner import InferenceConfig, SimulatedRunner


def make_telemetry(cpu: float = 30, ram: float = 40, gpu: dict | None = None) -> dict:
    return {
        "cpu_percent": cpu,
        "cpu_freq_mhz": 3000.0,
        "cpu_cores": 8,
        "ram_used_percent": ram,
        "ram_available_gb": 8.0,
        "gpu": gpu,
    }


def make_gpu(util: float = 20, used: float = 1000, total: float = 8000) -> dict:
    return {
        "name": "Test GPU",
        "gpu_util_percent": util,
        "vram_used_mb": used,
        "vram_total_mb": total,
        "gpu_temp_c": 50.0,
        "driver_version": "1.0",
        "gpu_count": 1,
    }


@pytest.fixture
def telemetry():
    return make_telemetry()


@pytest.fixture
def sim_runner():
    return SimulatedRunner(n_predict=64, cores=8, seed=7, noise=0.0)


@pytest.fixture
def base_config():
    return InferenceConfig(threads=4, batch=32, model_path="model.Q4_K_M.gguf")
