"""llamapilot — telemetry-aware autotuner for local llama.cpp inference."""

from __future__ import annotations

__version__ = "0.4.0"

from llamapilot.config import Settings, load_settings
from llamapilot.runner import (
    InferenceConfig,
    InferenceError,
    InferenceResult,
    LlamaCppRunner,
    Runner,
    SimulatedRunner,
    make_runner,
)

__all__ = [
    "InferenceConfig",
    "InferenceError",
    "InferenceResult",
    "LlamaCppRunner",
    "Runner",
    "Settings",
    "SimulatedRunner",
    "__version__",
    "load_settings",
    "make_runner",
]
