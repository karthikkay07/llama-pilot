"""Headless dashboard smoke test using Streamlit's AppTest harness."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

import llamapilot

APP = Path(llamapilot.__file__).with_name("dashboard.py")


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("LLAMAPILOT_RUNNER", "simulated")
    monkeypatch.setenv("LLAMAPILOT_DATA_DIR", str(tmp_path))
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.run()
    return at


def test_dashboard_renders_without_errors(app):
    assert not app.exception
    assert app.title[0].value == "GPU-aware LLM inference autopilot"
    labels = [m.label for m in app.metric]
    assert {"Workload", "Strategy", "Routed to", "Safety"} <= set(labels)


def test_dashboard_run_inference_logs_history(app, tmp_path):
    next(b for b in app.button if "Run inference" in b.label).click().run()
    assert not app.exception
    assert any(m.label == "Tokens/s" for m in app.metric)
    assert (tmp_path / "history.csv").exists()


def test_dashboard_bayesian_optimiser(app):
    app.sidebar.slider[2].set_value(5).run()  # Bayesian trials
    next(b for b in app.button if "Bayesian" in b.label).click().run()
    assert not app.exception
    assert any("Best:" in s.value for s in app.success)
