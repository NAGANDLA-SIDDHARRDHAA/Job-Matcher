"""/health tests with a fake DB pool and a fake model (no Docker, no network)."""
import pytest
from fastapi.testclient import TestClient

from app import main


class FakePool:
    def close(self):
        pass


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setenv("POSTGRES_PASSWORD", "test-password")
    monkeypatch.setattr(main, "load_model", lambda name: object())
    monkeypatch.setattr(main, "create_pool", lambda settings: FakePool())


def test_health_ok(monkeypatch):
    monkeypatch.setattr(main, "check_db", lambda pool: True)
    with TestClient(main.app) as client:
        r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "db": True, "model_loaded": True}


def test_health_503_when_db_down(monkeypatch):
    monkeypatch.setattr(main, "check_db", lambda pool: False)
    with TestClient(main.app) as client:
        r = client.get("/health")
    assert r.status_code == 503
    assert r.json() == {"status": "unavailable", "db": False, "model_loaded": True}


def test_startup_fails_fast_when_model_cannot_load(monkeypatch):
    def boom(name):
        raise OSError("model not found")

    monkeypatch.setattr(main, "load_model", boom)
    with pytest.raises(OSError):
        with TestClient(main.app):
            pass
