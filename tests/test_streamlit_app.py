"""Unit tests for streamlit_app.py -- the Streamlit frontend."""

from pathlib import Path

import pytest

streamlit = pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_SCRIPT = REPO_ROOT / "streamlit_app.py"


@pytest.fixture
def app():
    at = AppTest.from_file(str(APP_SCRIPT), default_timeout=60)
    at.run()
    assert not at.exception
    return at


class TestAppRendering:
    def test_app_runs_without_exceptions(self, app):
        assert not app.exception

    def test_sidebar_controls_are_rendered(self, app):
        assert len(app.sidebar.selectbox) >= 3
        assert len(app.sidebar.slider) >= 2
        assert len(app.sidebar.select_slider) >= 2
        assert len(app.sidebar.toggle) >= 2

    def test_main_config_metrics_are_rendered(self, app):
        labels = [metric.label for metric in app.metric]
        assert "Base Model" in labels
        assert "Epochs" in labels
        assert "Batch Size" in labels

    def test_sidebar_default_values(self, app):
        assert app.sidebar.selectbox[0].value == "Llama-3-8B"
        assert app.sidebar.slider[0].value == 3
        assert app.sidebar.select_slider[0].value == "2e-5"
        assert app.sidebar.toggle[0].value is True

    def test_train_button_is_present(self, app):
        assert len(app.button) == 1


class TestTrainingSimulation:
    def test_clicking_train_completes_and_shows_success(self, app):
        app.sidebar.slider[0].set_value(1)
        app.button[0].click().run()

        assert not app.exception
        assert len(app.success) >= 1
        assert "Fine-tuning complete" in app.success[-1].value

    def test_training_produces_metrics_after_completion(self, app):
        app.sidebar.slider[0].set_value(1)
        app.button[0].click().run()

        labels = {metric.label for metric in app.metric}
        assert {"Train Loss", "Step", "ETA"} <= labels