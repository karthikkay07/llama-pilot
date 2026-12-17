# Contributing to llamapilot

Thanks for your interest! Bug reports, ideas and pull requests are all welcome.

## Setup

```bash
git clone https://github.com/karthikkay07/llamapilot && cd llamapilot
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,dashboard]"
pre-commit install
```

You don't need llama.cpp or a GPU for development: the test suite uses
`SimulatedRunner` and fake telemetry.

## Before opening a PR

```bash
ruff check . && ruff format --check .
mypy src
pytest --cov
```

CI runs the same checks on Python 3.10–3.13 for Linux, macOS and Windows.

## Guidelines

- Keep pull requests focused. One feature or fix per PR.
- Add or update tests for behaviour changes.
- New inference backends implement the `Runner` protocol in `runner.py`
  (`run(prompt, config) -> InferenceResult`) and get registered in `make_runner()`.
- No machine-specific paths in code. New settings go in `config.Settings` with an env var.
- Update `CHANGELOG.md` under **Unreleased**.

## Reporting bugs

Please include the output of `llamapilot sysinfo --json`, the command you ran, and your
llama.cpp version (`llama-cli --version`).

## Code of conduct

This project follows the [Code of Conduct](CODE_OF_CONDUCT.md).
