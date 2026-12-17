# Changelog

All notable changes are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.4.0] - 2026-12-17

The project is renamed from **gpu-aware-optimiser** to **llamapilot** and restructured
into an installable package.

### Added
- `llamapilot` CLI with `sysinfo`, `run`, `recommend`, `optimize`, `bench`, `stress`,
  `history` and `dashboard` subcommands, all with `--json` output.
- `SimulatedRunner`: explore every feature without llama.cpp, a model or a GPU.
- Configuration through `llamapilot.toml`, `LLAMAPILOT_*` environment variables and CLI flags.
- Parsing for both new (`Generation: N t/s`) and classic (`llama_perf_context_print`)
  llama.cpp output; TTFT taken from prompt-eval time when available.
- GPU routing now offloads layers (`-ngl`) for real.
- Test suite (60+ tests, ~94% coverage), a CI matrix on 3.10–3.13 for Linux, macOS and
  Windows, pre-commit hooks, and docs.

### Changed
- ~50 top-level scripts consolidated into 13 cohesive modules under `src/llamapilot/`.
- Module-level globals (cooldown, knowledge base, autonomy state) replaced with objects.
- `recommend_config` now honours an explicit `mode` and returns reasons.
- Thread bounds follow the host CPU count instead of a hardcoded 12.

### Fixed
- GPU telemetry was never collected: `subprocess.run` was called with both
  `capture_output` and `stderr`, which raises, and the error was silently swallowed.
- Hardcoded Windows model and binary paths.
- Scripts ran inference at import time.
- Missing throughput (unparsed output) crashed scoring.
- Batch could grow right after a latency spike.

### Removed
- Committed run artifacts (`logs/`, `stress_report.*`, `best_config.json`).

[Unreleased]: https://github.com/karthikkay07/llamapilot/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/karthikkay07/llamapilot/releases/tag/v0.4.0
