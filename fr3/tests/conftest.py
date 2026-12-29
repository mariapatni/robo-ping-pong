"""Tests never see real runners going on this machine (a live arm run must not change what a test finds)."""
import pytest


@pytest.fixture(autouse=True)
def _no_live_runners(monkeypatch):
    from fr3.dash import realrun
    monkeypatch.setattr(realrun, "find_runners", lambda: [])
