"""Unit tests for main.py -- the CLI entry point."""

import runpy
import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
MAIN_SCRIPT = REPO_ROOT / "main.py"

EXPECTED_BANNER = "Starting llm-finetuning-pipeline..."


@pytest.fixture
def fake_uvicorn(monkeypatch):
    uvicorn_module = types.ModuleType("uvicorn")
    monkeypatch.setitem(sys.modules, "uvicorn", uvicorn_module)
    return uvicorn_module


def test_import_is_side_effect_free(fake_uvicorn, capsys):
    import main as main_module

    assert main_module.__name__ == "main"
    assert capsys.readouterr().out == ""


def test_cli_entrypoint_prints_banner(fake_uvicorn, capsys):
    runpy.run_path(str(MAIN_SCRIPT), run_name="__main__")
    assert EXPECTED_BANNER in capsys.readouterr().out