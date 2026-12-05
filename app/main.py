"""FastAPI web server, API endpoints, SSE progress streaming, and SPA serving."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app import __version__
from app.agent import ResearchAgent
from app.config import BASE_DIR, Settings, configure_logging, load_settings
from app.document_processor import chunk_text, extract_text_from_bytes
from app.models import FollowUpEntry, FollowUpRequest, ResearchRequest, ResearchSession, UploadedDocument
from app.security import sanitize_filename, validate_upload
from app.storage import ResearchStorage

logger = logging.getLogger(__name__)
STATIC_DIR = BASE_DIR / "static"


def create_app(
    settings: Settings | None = None,
    storage: ResearchStorage | None = None,
    agent: ResearchAgent | None = None,
) -> FastAPI:
    """Application factory supporting clean dependency injection for tests."""
    cfg = settings or load_settings()
    configure_logging(cfg)

    store = storage or ResearchStorage(cfg.database_path)
    research_agent = agent or ResearchAgent(cfg, store)
    background_tasks: set[asyncio.Task] = set()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        for task in list(background_tasks):
            task.cancel()
        if storage is None:
            store.close()

    app = FastAPI(
        title="Autonomous AI Research Agent",
        version=__version__,
        lifespan=lifespan,
    )

    if cfg.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cfg.cors_origins,
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=["Content-Type"],
        )

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response: Response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none';"
        )
        return response

    app.state.settings = cfg
    app.state.storage = store
    app.state.agent = research_agent

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def index():
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="UI not found.")
        return FileResponse(str(index_file))

    @app.get("/health")
    async def health():
        return {
            "status": "ok",
            "version": __version__,
            "providers": cfg.available_providers(),
            "search_configured": cfg.has_tavily(),
        }

    @app.get("/api/config")
    async def get_public_config():
        return {
            "providers": cfg.available_providers(),
            "default_provider": cfg.llm_provider,
            "gemini_model": cfg.gemini_model,
            "groq_model": cfg.groq_model,
            "search_configured": cfg.has_tavily(),
            "max_upload_mb": cfg.max_upload_bytes // (1024 * 1024),
            "allowed_extensions": [".txt", ".md", ".csv", ".json", ".pdf"],
        }

    # --- Documents ---

    @app.post("/api/documents", response_model=UploadedDocument, status_code=201)
    async def upload_document(file: UploadFile = File(...)):
        raw = await file.read(cfg.max_upload_bytes + 1)
        try:
            safe_name, ext = validate_upload(
                file.filename or "document.txt", raw, cfg.max_upload_bytes
            )
            extracted = extract_text_from_bytes(safe_name, ext, raw)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        chunks = chunk_text(extracted)
        doc_id = str(uuid.uuid4())
        return store.save_document(
            doc_id=doc_id,
            filename=safe_name,
            file_type=ext,
            size_bytes=len(raw),
            full_text=extracted,
            chunks=chunks,
        )

    @app.get("/api/documents", response_model=list[UploadedDocument])
    async def list_documents():
        return store.list_documents()

    @app.delete("/api/documents/{doc_id}")
    async def delete_document(doc_id: str):
        if not store.delete_document(doc_id):
            raise HTTPException(status_code=404, detail="Document not found.")
        return {"deleted": doc_id}

    # --- Research Runs ---

    @app.post("/api/research", response_model=ResearchSession, status_code=202)
    async def start_research(payload: ResearchRequest):
        if not cfg.available_providers():
            raise HTTPException(
                status_code=503,
                detail="No LLM provider API key configured on the server.",
            )
        if not payload.use_web_search and not payload.document_ids:
            raise HTTPException(
                status_code=400,
                detail="Enable web search or select at least one uploaded document.",
            )

        if payload.document_ids:
            found_docs = store.get_documents_with_chunks(payload.document_ids)
            if len(found_docs) != len(set(payload.document_ids)):
                raise HTTPException(
                    status_code=400,
                    detail="One or more selected document IDs were not found.",
                )

        session = research_agent.create_initial_session(payload)
        task = asyncio.create_task(research_agent.run_research(session.session_id, payload))
        background_tasks.add(task)
        task.add_done_callback(background_tasks.discard)
        return session

    @app.get("/api/research")
    async def list_sessions():
        return store.list_sessions()

    @app.get("/api/research/{session_id}", response_model=ResearchSession)
    async def get_session(session_id: str):
        session = store.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Research session not found.")
        return session

    @app.get("/api/research/{session_id}/stream")
    async def stream_session(session_id: str, request: Request):
        initial = store.get_session(session_id)
        if not initial:
            raise HTTPException(status_code=404, detail="Research session not found.")

        async def event_generator() -> AsyncGenerator[str, None]:
            last_fingerprint = ""
            while True:
                if await request.is_disconnected():
                    break
                current = store.get_session(session_id)
                if not current:
                    break
                fingerprint = f"{current.updated_at}:{current.status}:{current.progress_pct}"
                if fingerprint != last_fingerprint:
                    last_fingerprint = fingerprint
                    yield f"data: {current.model_dump_json()}\n\n"
                if current.status in {"completed", "failed"}:
                    break
                await asyncio.sleep(0.5)

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    @app.delete("/api/research/{session_id}")
    async def delete_session(session_id: str):
        if not store.delete_session(session_id):
            raise HTTPException(status_code=404, detail="Research session not found.")
        return {"deleted": session_id}

    @app.post("/api/research/{session_id}/followup", response_model=FollowUpEntry)
    async def ask_followup(session_id: str, payload: FollowUpRequest):
        session = store.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Research session not found.")
        if session.status != "completed":
            raise HTTPException(
                status_code=409,
                detail="Follow-up questions require a completed research session.",
            )
        try:
            return await research_agent.answer_followup(session, payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.get("/api/research/{session_id}/export")
    async def export_markdown(session_id: str):
        session = store.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Research session not found.")
        if not session.report_markdown:
            raise HTTPException(status_code=409, detail="Report is not ready yet.")
        safe_base = sanitize_filename(f"research_{session.session_id[:8]}.md")
        return PlainTextResponse(
            content=session.report_markdown,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{safe_base}"'},
        )

    return app


app = create_app()
