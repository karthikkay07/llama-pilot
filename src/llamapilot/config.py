"""Runtime configuration.

Settings are resolved in this order, later sources winning:

1. built-in defaults
2. a TOML file: ``$LLAMAPILOT_CONFIG`` or ``./llamapilot.toml`` if present
3. ``LLAMAPILOT_*`` environment variables
4. explicit overrides (e.g. CLI flags)

Nothing in the package hardcodes a machine-specific path.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - exercised only on 3.10
    import tomli as tomllib

DEFAULT_PROMPT = "Explain GPUs simply."

STRESS_PROMPTS: tuple[str, ...] = (
    DEFAULT_PROMPT,
    "Explain neural networks in detail.",
    "Write a long essay about AI systems.",
)

RUNNERS = ("llama.cpp", "simulated")

CONFIG_ENV = "LLAMAPILOT_CONFIG"
DEFAULT_CONFIG_FILE = "llamapilot.toml"


@dataclass(frozen=True)
class Settings:
    """All tunables in one place."""

    llama_cli: str = "llama-cli"
    """Path to the llama.cpp ``llama-cli`` binary (or its name on ``PATH``)."""

    models: dict[str, str] = field(default_factory=dict)
    """Named GGUF models, e.g. ``{"q4": "/models/tinyllama.Q4_K_M.gguf"}``."""

    default_model: str | None = None
    """Key in ``models`` (or a path) used when no model is specified."""

    runner: str = "llama.cpp"
    """``llama.cpp`` for real inference, ``simulated`` for a hardware-free demo."""

    data_dir: Path = Path(".llamapilot")
    """Where run history, decision trails and best configs are written."""

    n_predict: int = 128
    timeout_sec: float = 300.0
    gpu_layers: int = 99
    """Layers offloaded (``-ngl``) when the GPU backend is selected."""

    extra_args: tuple[str, ...] = ("--single-turn",)
    """Extra flags appended to every ``llama-cli`` invocation."""

    prompt: str = DEFAULT_PROMPT
    max_threads: int = field(default_factory=lambda: os.cpu_count() or 8)

    # ------------------------------------------------------------------ paths
    @property
    def history_file(self) -> Path:
        return self.data_dir / "history.csv"

    @property
    def decision_trail_file(self) -> Path:
        return self.data_dir / "decision_trail.jsonl"

    @property
    def best_config_file(self) -> Path:
        return self.data_dir / "best_config.json"

    # ----------------------------------------------------------------- models
    def resolve_model(self, name_or_path: str | None = None) -> tuple[str, str | None]:
        """Return ``(label, path)`` for a model key, a raw path, or the default.

        The path is ``None`` when nothing is configured; the simulated runner
        accepts that, the llama.cpp runner will raise a helpful error.
        """
        key = name_or_path or self.default_model
        if key is None and self.models:
            key = next(iter(self.models))
        if key is None:
            return "default", None
        if key in self.models:
            return key, self.models[key]
        return Path(key).stem, key

    def with_overrides(self, **overrides: Any) -> Settings:
        clean = {k: v for k, v in overrides.items() if v is not None}
        if "data_dir" in clean:
            clean["data_dir"] = Path(clean["data_dir"]).expanduser()
        return replace(self, **clean)


_ENV_MAP: dict[str, str] = {
    "LLAMAPILOT_LLAMA_CLI": "llama_cli",
    "LLAMAPILOT_MODEL": "default_model",
    "LLAMAPILOT_RUNNER": "runner",
    "LLAMAPILOT_DATA_DIR": "data_dir",
    "LLAMAPILOT_N_PREDICT": "n_predict",
    "LLAMAPILOT_TIMEOUT": "timeout_sec",
    "LLAMAPILOT_GPU_LAYERS": "gpu_layers",
    "LLAMAPILOT_PROMPT": "prompt",
    "LLAMAPILOT_MAX_THREADS": "max_threads",
}


def _coerce(name: str, value: Any) -> Any:
    types = {f.name: f.type for f in fields(Settings)}
    kind = str(types[name])
    if name == "data_dir":
        return Path(str(value)).expanduser()
    if name == "llama_cli":
        return os.path.expanduser(str(value))
    if name == "models":
        return {str(k): os.path.expanduser(str(v)) for k, v in dict(value).items()}
    if name == "extra_args":
        return tuple(str(v) for v in value)
    if kind.startswith("int"):
        return int(value)
    if kind.startswith("float"):
        return float(value)
    return value


def load_settings(
    config_file: str | os.PathLike[str] | None = None,
    env: dict[str, str] | None = None,
) -> Settings:
    """Build :class:`Settings` from defaults, a TOML file and the environment."""
    env = dict(os.environ if env is None else env)
    values: dict[str, Any] = {}

    path = config_file or env.get(CONFIG_ENV)
    if path is None and Path(DEFAULT_CONFIG_FILE).is_file():
        path = DEFAULT_CONFIG_FILE
    if path is not None:
        with open(path, "rb") as fh:
            data = tomllib.load(fh)
        known = {f.name for f in fields(Settings)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown setting(s) in {path}: {', '.join(sorted(unknown))}")
        values.update({k: _coerce(k, v) for k, v in data.items()})

    for var, name in _ENV_MAP.items():
        raw = env.get(var, "").strip()
        if raw:
            values[name] = _coerce(name, raw)

    settings = Settings(**values)
    if settings.runner not in RUNNERS:
        raise ValueError(f"runner must be one of {RUNNERS}, got {settings.runner!r}")
    return settings
