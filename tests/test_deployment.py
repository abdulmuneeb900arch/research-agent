"""Deployment configuration and secret-hygiene verification tests."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def test_deployment_and_config_files_present():
    required = [
        ".env.example",
        ".gitignore",
        "requirements.txt",
        "Dockerfile",
        "render.yaml",
        "vercel.json",
        "app/main.py",
        "README.md",
    ]
    for name in required:
        assert (BASE_DIR / name).is_file(), f"Missing {name}"


def test_vercel_entrypoint_and_config_valid():
    vercel_cfg = json.loads((BASE_DIR / "vercel.json").read_text(encoding="utf-8"))
    assert "app/main.py" in vercel_cfg.get("functions", {})
    assert vercel_cfg["functions"]["app/main.py"].get("includeFiles") == "static/**"

    mod = importlib.import_module("app.main")
    assert hasattr(mod, "app")


def test_clean_import_with_vercel_and_readonly_db_regression(monkeypatch, tmp_path: Path):
    """Regression test: importing app.main under VERCEL=1 with read-only DB path must not crash."""
    import sqlite3
    import sys

    real_connect = sqlite3.connect

    def readonly_connect(target, *args, **kwargs):
        if "readonly_var_task" in str(target):
            raise OSError(30, "Read-only file system")
        return real_connect(target, *args, **kwargs)

    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "readonly_var_task" / "research_agent.db"))
    monkeypatch.setattr(sqlite3, "connect", readonly_connect)
    sys.modules.pop("app.main", None)

    mod = importlib.import_module("app.main")
    from fastapi.testclient import TestClient

    with TestClient(mod.app) as client:
        assert client.get("/").status_code == 200
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["serverless"] is True
    sys.modules.pop("app.main", None)


def test_storage_readonly_path_falls_back_gracefully(monkeypatch, tmp_path: Path):
    import sqlite3
    from app.storage import ResearchStorage

    real_connect = sqlite3.connect

    def guarded_connect(target, *args, **kwargs):
        if "readonly_dir" in str(target):
            raise OSError(30, "Read-only file system")
        return real_connect(target, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", guarded_connect)
    store = ResearchStorage(tmp_path / "readonly_dir" / "research.db")
    assert store.storage_mode in {"ephemeral_tmp", "in_memory"}
    store.close()


def test_gitignore_excludes_env_and_db():
    gitignore = (BASE_DIR / ".gitignore").read_text(encoding="utf-8")
    assert ".env" in gitignore
    assert "*.db" in gitignore
    assert "data/" in gitignore


def test_dockerfile_security_and_healthcheck():
    dockerfile = (BASE_DIR / "Dockerfile").read_text(encoding="utf-8")
    assert "USER appuser" in dockerfile
    assert "HEALTHCHECK" in dockerfile
    assert "uvicorn app.main:app" in dockerfile


def test_env_example_contains_no_real_secrets():
    example = (BASE_DIR / ".env.example").read_text(encoding="utf-8")
    assert "GEMINI_API_KEY=" in example
    assert "TAVILY_API_KEY=" in example
    assert "AIzaSy" not in example
    assert "tvly-dev" not in example
