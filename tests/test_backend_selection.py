"""Tests for explicit QEC benchmark backend selection."""
import pytest

from scripts import run_benchmark


def test_auto_selects_stim_when_available(monkeypatch):
    monkeypatch.setattr(run_benchmark, "stim_available", lambda: True)
    assert run_benchmark.resolve_backend("auto") == "stim"


def test_auto_refuses_silent_builtin_fallback(monkeypatch):
    monkeypatch.setattr(run_benchmark, "stim_available", lambda: False)
    with pytest.raises(RuntimeError, match="refusing to silently fall back"):
        run_benchmark.resolve_backend("auto")


def test_builtin_backend_requires_explicit_selection(monkeypatch):
    monkeypatch.setattr(run_benchmark, "stim_available", lambda: False)
    assert run_benchmark.resolve_backend("builtin") == "builtin"
