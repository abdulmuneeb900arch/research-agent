"""Tests for LLM client model configuration, error handling, and Gemini->Groq fallback."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest

from app.config import DEFAULT_GEMINI_MODEL, DEFAULT_GROQ_MODEL, Settings, load_settings
from app.llm_client import LLMClient, LLMError


def _make_settings(
    tmp_path: Path,
    gemini_model: str = DEFAULT_GEMINI_MODEL,
    groq_model: str = DEFAULT_GROQ_MODEL,
) -> Settings:
    return Settings(
        gemini_api_key="AIzaTestGeminiKey1234567890",
        groq_api_key="gsk_TestGroqKey12345678901234",
        tavily_api_key="",
        llm_provider="auto",
        gemini_model=gemini_model,
        groq_model=groq_model,
        app_host="127.0.0.1",
        app_port=8000,
        database_path=tmp_path / "llm_test.db",
        log_level="INFO",
        request_timeout_seconds=10.0,
        max_upload_bytes=1024 * 1024,
        cors_origins=[],
    )


def test_configured_model_defaults_and_env_override(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    s_default = load_settings()
    assert s_default.gemini_model == "gemini-3.5-flash-lite"
    assert s_default.groq_model == "openai/gpt-oss-120b"

    monkeypatch.setenv("GEMINI_MODEL", "models/gemini-3.5-flash")
    monkeypatch.setenv("GROQ_MODEL", "qwen/qwen3.8-27b")
    s_custom = load_settings()
    assert s_custom.gemini_model == "gemini-3.5-flash"
    assert s_custom.groq_model == "qwen/qwen3.8-27b"


def test_gemini_success_skips_thought_parts(tmp_path: Path):
    settings = _make_settings(tmp_path)
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"thought": True, "text": "internal reasoning"},
                                {"text": "Final verified answer."},
                            ]
                        }
                    }
                ]
            },
        )

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = LLMClient(settings, http_client=http)
            text, used = await client.complete("sys", "user")
            assert used == "gemini"
            assert text == "Final verified answer."
            assert f"models/{DEFAULT_GEMINI_MODEL}:generateContent" in seen_urls[0]

    asyncio.run(_run())


def test_gemini_404_not_retried_and_falls_back_to_groq(tmp_path: Path):
    settings = _make_settings(tmp_path)
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        calls.append(url)
        if "generativelanguage.googleapis.com" in url:
            return httpx.Response(404, json={"error": {"code": 404, "message": "model not found"}})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Groq backup response."}}]},
        )

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = LLMClient(settings, http_client=http)
            text, used = await client.complete("sys", "user", provider="auto")
            assert used == "groq"
            assert text == "Groq backup response."
            # Ensure 404 was NOT retried on Gemini (1 Gemini call + 1 Groq call)
            assert len(calls) == 2

    asyncio.run(_run())


def test_both_providers_failing_raises_concise_redacted_error(tmp_path: Path):
    settings = _make_settings(tmp_path)

    def handler(request: httpx.Request) -> httpx.Response:
        if "generativelanguage.googleapis.com" in str(request.url):
            return httpx.Response(404, text=f"bad key {settings.gemini_api_key}")
        return httpx.Response(404, text=f"bad groq key {settings.groq_api_key}")

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = LLMClient(settings, http_client=http)
            with pytest.raises(LLMError) as exc_info:
                await client.complete("sys", "user")
            msg = str(exc_info.value)
            assert "All LLM providers failed" in msg
            assert settings.gemini_api_key not in msg
            assert settings.groq_api_key not in msg

    asyncio.run(_run())


def test_invalid_model_id_rejected(tmp_path: Path):
    settings = _make_settings(tmp_path, gemini_model="invalid model id!", groq_model="bad space")

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200))) as http:
            client = LLMClient(settings, http_client=http)
            with pytest.raises(LLMError, match="Invalid configured model ID"):
                await client.complete("sys", "user")

    asyncio.run(_run())
