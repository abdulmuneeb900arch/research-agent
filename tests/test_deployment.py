"""Deployment configuration and secret-hygiene verification tests."""

from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def test_deployment_and_config_files_present():
    required = [
        ".env.example",
        ".gitignore",
        "requirements.txt",
        "Dockerfile",
        "render.yaml",
        "README.md",
    ]
    for name in required:
        assert (BASE_DIR / name).is_file(), f"Missing {name}"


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
