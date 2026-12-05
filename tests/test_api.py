"""FastAPI API, validation, UI serving, and error-handling tests."""

from __future__ import annotations

import json
import time
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from app.agent import ResearchAgent
from app.config import Settings
from app.llm_client import LLMClient
from app.main import create_app
from app.search_client import SearchClient
from app.storage import ResearchStorage


def _build_test_client(tmp_path: Path) -> tuple[TestClient, ResearchStorage]:
    settings = Settings(
        gemini_api_key="AIzaTestKey123456789012345",
        groq_api_key="",
        tavily_api_key="tvly-test-api-key",
        llm_provider="auto",
        gemini_model="gemini-3.5-flash-lite",
        groq_model="openai/gpt-oss-120b",
        app_host="127.0.0.1",
        app_port=8000,
        database_path=tmp_path / "api_test.db",
        log_level="INFO",
        request_timeout_seconds=10.0,
        max_upload_bytes=1024 * 1024,
        cors_origins=[],
    )
    storage = ResearchStorage(settings.database_path)

    def llm_handler(request: httpx.Request) -> httpx.Response:
        prompt_text = request.content.decode()
        if "search_queries" in prompt_text:
            content = json.dumps({"objective": "Test objective", "sub_questions": ["Sub 1"], "search_queries": ["query 1"]})
        elif "knowledge_gaps" in prompt_text:
            content = json.dumps({"facts": ["Verified fact [1]."], "interpretations": [], "contradictions": [], "knowledge_gaps": [], "confidence_note": "Good."})
        elif "Follow-up Question" in prompt_text:
            content = "Grounded follow-up answer [1]."
        else:
            content = "## Executive Summary\nSummary with citation [1]."
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": content}]}}]})

    def search_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "Public Article",
                        "url": "https://example.com/article",
                        "content": "Detailed public evidence content for API integration test. " * 12,
                        "score": 0.95,
                    }
                ]
            },
        )

    agent = ResearchAgent(
        settings,
        storage,
        llm_client=LLMClient(settings, http_client=httpx.AsyncClient(transport=httpx.MockTransport(llm_handler))),
        search_client=SearchClient(settings, http_client=httpx.AsyncClient(transport=httpx.MockTransport(search_handler))),
    )
    app = create_app(settings=settings, storage=storage, agent=agent)
    return TestClient(app), storage


def test_ui_health_and_security_headers(tmp_path: Path):
    client, storage = _build_test_client(tmp_path)
    with client:
        res_root = client.get("/")
        assert res_root.status_code == 200
        assert "Autonomous AI Research Agent" in res_root.text
        assert res_root.headers["x-content-type-options"] == "nosniff"
        assert res_root.headers["x-frame-options"] == "DENY"
        assert "default-src 'self'" in res_root.headers["content-security-policy"]

        res_health = client.get("/health")
        assert res_health.status_code == 200
        data = res_health.json()
        assert data["status"] == "ok"
        assert data["providers"] == ["gemini"]
        assert data["search_configured"] is True
        assert "AIza" not in res_health.text

        res_cfg = client.get("/api/config")
        assert res_cfg.status_code == 200
        assert "tvly" not in res_cfg.text
    storage.close()


def test_document_upload_and_validation_errors(tmp_path: Path):
    client, storage = _build_test_client(tmp_path)
    with client:
        bad = client.post(
            "/api/documents",
            files={"file": ("script.sh", b"#!/bin/bash\necho hi", "text/plain")},
        )
        assert bad.status_code == 400

        ok = client.post(
            "/api/documents",
            files={"file": ("evidence.txt", b"Key metric improved 42% in 2025.", "text/plain")},
        )
        assert ok.status_code == 201
        doc = ok.json()
        assert doc["filename"] == "evidence.txt"

        listing = client.get("/api/documents")
        assert listing.status_code == 200
        assert len(listing.json()) == 1

        deleted = client.delete(f"/api/documents/{doc['doc_id']}")
        assert deleted.status_code == 200
    storage.close()


def test_research_lifecycle_export_and_followup(tmp_path: Path):
    client, storage = _build_test_client(tmp_path)
    with client:
        invalid = client.post("/api/research", json={"question": "hi"})
        assert invalid.status_code == 422

        no_source = client.post(
            "/api/research",
            json={"question": "Valid question", "use_web_search": False, "document_ids": []},
        )
        assert no_source.status_code == 400

        started = client.post(
            "/api/research",
            json={"question": "What does the public article state?", "depth": "quick"},
        )
        assert started.status_code == 202
        sid = started.json()["session_id"]

        final_data = None
        for _ in range(30):
            poll = client.get(f"/api/research/{sid}")
            assert poll.status_code == 200
            final_data = poll.json()
            if final_data["status"] in {"completed", "failed"}:
                break
            time.sleep(0.05)

        assert final_data is not None
        assert final_data["status"] == "completed"
        assert "[1]" in final_data["report_markdown"]

        exported = client.get(f"/api/research/{sid}/export")
        assert exported.status_code == 200
        assert "Executive Summary" in exported.text

        fu = client.post(f"/api/research/{sid}/followup", json={"question": "Summarize citation 1"})
        assert fu.status_code == 200
        assert fu.json()["citations_used"] == ["1"]

        not_found = client.get("/api/research/does-not-exist")
        assert not_found.status_code == 404
    storage.close()


def test_serverless_inline_mode_and_stateless_followup(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("VERCEL", "1")
    from app.config import load_settings

    cfg = load_settings()
    assert cfg.is_serverless is True
    assert cfg.execution_mode == "inline"

    settings = Settings(
        gemini_api_key="AIzaTestKey123456789012345",
        groq_api_key="",
        tavily_api_key="",
        llm_provider="auto",
        gemini_model="gemini-3.5-flash-lite",
        groq_model="openai/gpt-oss-120b",
        app_host="127.0.0.1",
        app_port=8000,
        database_path=tmp_path / "serverless.db",
        log_level="INFO",
        request_timeout_seconds=10.0,
        max_upload_bytes=1024 * 1024,
        cors_origins=[],
        is_serverless=True,
        execution_mode="inline",
    )
    storage = ResearchStorage(settings.database_path)

    def llm_handler(request: httpx.Request) -> httpx.Response:
        prompt_text = request.content.decode()
        if "search_queries" in prompt_text:
            content = json.dumps({"objective": "Analyze inline doc", "sub_questions": ["Key point?"], "search_queries": ["key point"]})
        elif "knowledge_gaps" in prompt_text:
            content = json.dumps({"facts": ["Inline document states latency dropped 40% [1]."], "interpretations": [], "contradictions": [], "knowledge_gaps": [], "confidence_note": "Single inline doc."})
        elif "Follow-up Question" in prompt_text:
            content = "Latency dropped 40% per the inline document [1]."
        else:
            content = "## Executive Summary\nLatency dropped 40% [1]."
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": content}]}}]})

    agent = ResearchAgent(
        settings,
        storage,
        llm_client=LLMClient(settings, http_client=httpx.AsyncClient(transport=httpx.MockTransport(llm_handler))),
    )
    app = create_app(settings=settings, storage=storage, agent=agent)

    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["serverless"] is True
        assert health["execution_mode"] == "inline"

        res = client.post(
            "/api/research",
            json={
                "question": "What happened to latency?",
                "depth": "quick",
                "use_web_search": False,
                "document_ids": ["remote-doc-1"],
                "inline_documents": [
                    {
                        "doc_id": "remote-doc-1",
                        "filename": "report.txt",
                        "text": "Latency dropped 40% after caching.",
                    }
                ],
            },
        )
        assert res.status_code == 200
        session_data = res.json()
        assert session_data["status"] == "completed"
        assert "[1]" in session_data["report_markdown"]

        # Simulate follow-up hitting a fresh instance where session is NOT in SQLite
        storage.delete_session(session_data["session_id"])
        fu = client.post(
            f"/api/research/{session_data['session_id']}/followup",
            json={"question": "How much did latency drop?", "session_context": session_data},
        )
        assert fu.status_code == 200
        assert fu.json()["citations_used"] == ["1"]

    storage.close()
