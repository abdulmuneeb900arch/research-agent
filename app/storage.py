"""SQLite persistence layer for research sessions and uploaded documents."""

from __future__ import annotations

import json
import logging
import sqlite3
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

from app.models import (
    AnalysisInsights,
    ExecutionStep,
    FollowUpEntry,
    ResearchPlan,
    ResearchSession,
    SourceEvidence,
    UploadedDocument,
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ResearchStorage:
    """Thread-safe SQLite store for uploaded documents and research sessions."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self.storage_mode = "persistent_sqlite"
        self._conn = self._connect_with_fallback(db_path)
        self._conn.row_factory = sqlite3.Row
        try:
            self._init_schema()
        except (OSError, sqlite3.OperationalError) as exc:
            logger.warning("SQLite schema init failed (%s); switching to in-memory SQLite.", exc)
            self._conn.close()
            self.storage_mode = "in_memory"
            self._conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._init_schema()

    def _connect_with_fallback(self, requested_path: Path) -> sqlite3.Connection:
        """Open SQLite DB, falling back safely to /tmp or :memory: on read-only filesystems."""
        try:
            requested_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(requested_path), check_same_thread=False)
            conn.execute("PRAGMA journal_mode=WAL;")
            self.db_path = requested_path
            if str(requested_path).startswith(tempfile.gettempdir()):
                self.storage_mode = "ephemeral_tmp"
            return conn
        except (OSError, sqlite3.OperationalError) as exc:
            logger.warning(
                "Primary SQLite path '%s' unavailable (%s); falling back to temp/memory.",
                requested_path,
                exc,
            )

        tmp_path = Path(tempfile.gettempdir()) / "research_agent.db"
        try:
            tmp_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(tmp_path), check_same_thread=False)
            conn.execute("PRAGMA journal_mode=WAL;")
            self.db_path = tmp_path
            self.storage_mode = "ephemeral_tmp"
            return conn
        except (OSError, sqlite3.OperationalError) as exc:
            logger.warning(
                "Temp SQLite path '%s' unavailable (%s); using in-memory SQLite.",
                tmp_path,
                exc,
            )
            self.storage_mode = "in_memory"
            return sqlite3.connect(":memory:", check_same_thread=False)

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    char_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    preview TEXT NOT NULL,
                    full_text TEXT NOT NULL,
                    chunks_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    question TEXT NOT NULL,
                    depth TEXT NOT NULL,
                    status TEXT NOT NULL,
                    progress_pct INTEGER NOT NULL,
                    provider_used TEXT,
                    use_web_search INTEGER NOT NULL,
                    document_ids_json TEXT NOT NULL,
                    allowed_domains_json TEXT NOT NULL,
                    plan_json TEXT,
                    sources_json TEXT NOT NULL,
                    analysis_json TEXT,
                    report_markdown TEXT NOT NULL,
                    steps_json TEXT NOT NULL,
                    followups_json TEXT NOT NULL,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # --- Documents ---

    def save_document(
        self,
        doc_id: str,
        filename: str,
        file_type: str,
        size_bytes: int,
        full_text: str,
        chunks: list[str],
    ) -> UploadedDocument:
        now = utc_now_iso()
        preview = full_text[:280].replace("\n", " ").strip()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO documents (
                    doc_id, filename, file_type, size_bytes, char_count,
                    chunk_count, preview, full_text, chunks_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_id,
                    filename,
                    file_type,
                    size_bytes,
                    len(full_text),
                    len(chunks),
                    preview,
                    full_text,
                    json.dumps(chunks),
                    now,
                ),
            )
            self._conn.commit()
        return UploadedDocument(
            doc_id=doc_id,
            filename=filename,
            file_type=file_type,
            size_bytes=size_bytes,
            char_count=len(full_text),
            chunk_count=len(chunks),
            preview=preview,
            created_at=now,
        )

    def list_documents(self) -> list[UploadedDocument]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT doc_id, filename, file_type, size_bytes, char_count,
                       chunk_count, preview, created_at
                FROM documents
                ORDER BY created_at DESC
                """
            ).fetchall()
        return [UploadedDocument(**dict(r)) for r in rows]

    def get_documents_with_chunks(self, doc_ids: list[str]) -> list[dict[str, Any]]:
        if not doc_ids:
            return []
        placeholders = ",".join("?" for _ in doc_ids)
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT doc_id, filename, file_type, size_bytes, char_count,
                       chunk_count, preview, chunks_json, created_at
                FROM documents
                WHERE doc_id IN ({placeholders})
                """,
                tuple(doc_ids),
            ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["chunks"] = json.loads(item.pop("chunks_json"))
            results.append(item)
        return results

    def delete_document(self, doc_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            self._conn.commit()
            return cur.rowcount > 0

    # --- Sessions ---

    def save_session(self, session: ResearchSession) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO sessions (
                    session_id, question, depth, status, progress_pct, provider_used,
                    use_web_search, document_ids_json, allowed_domains_json,
                    plan_json, sources_json, analysis_json, report_markdown,
                    steps_json, followups_json, error, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    status=excluded.status,
                    progress_pct=excluded.progress_pct,
                    provider_used=excluded.provider_used,
                    plan_json=excluded.plan_json,
                    sources_json=excluded.sources_json,
                    analysis_json=excluded.analysis_json,
                    report_markdown=excluded.report_markdown,
                    steps_json=excluded.steps_json,
                    followups_json=excluded.followups_json,
                    error=excluded.error,
                    updated_at=excluded.updated_at
                """,
                (
                    session.session_id,
                    session.question,
                    session.depth,
                    session.status,
                    session.progress_pct,
                    session.provider_used,
                    1 if session.use_web_search else 0,
                    json.dumps(session.document_ids),
                    json.dumps(session.allowed_domains),
                    session.plan.model_dump_json() if session.plan else None,
                    json.dumps([s.model_dump() for s in session.sources]),
                    session.analysis.model_dump_json() if session.analysis else None,
                    session.report_markdown,
                    json.dumps([st.model_dump() for st in session.steps]),
                    json.dumps([fu.model_dump() for fu in session.followups]),
                    session.error,
                    session.created_at,
                    session.updated_at,
                ),
            )
            self._conn.commit()

    def _row_to_session(self, row: sqlite3.Row) -> ResearchSession:
        plan = ResearchPlan.model_validate_json(row["plan_json"]) if row["plan_json"] else None
        analysis = (
            AnalysisInsights.model_validate_json(row["analysis_json"])
            if row["analysis_json"]
            else None
        )
        sources = [SourceEvidence(**s) for s in json.loads(row["sources_json"])]
        steps = [ExecutionStep(**st) for st in json.loads(row["steps_json"])]
        followups = [FollowUpEntry(**fu) for fu in json.loads(row["followups_json"])]
        return ResearchSession(
            session_id=row["session_id"],
            question=row["question"],
            depth=row["depth"],
            status=row["status"],
            progress_pct=row["progress_pct"],
            provider_used=row["provider_used"],
            use_web_search=bool(row["use_web_search"]),
            document_ids=json.loads(row["document_ids_json"]),
            allowed_domains=json.loads(row["allowed_domains_json"]),
            plan=plan,
            sources=sources,
            analysis=analysis,
            report_markdown=row["report_markdown"],
            steps=steps,
            followups=followups,
            error=row["error"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def get_session(self, session_id: str) -> Optional[ResearchSession]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        return self._row_to_session(row) if row else None

    def list_sessions(self, limit: int = 25) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT session_id, question, depth, status, progress_pct,
                       provider_used, created_at, updated_at
                FROM sessions
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            self._conn.commit()
            return cur.rowcount > 0
