"""Safe text extraction and relevance chunking for uploaded research documents."""

from __future__ import annotations

import csv
import io
import json
import re
from typing import Iterable

from pypdf import PdfReader


_WORD_RE = re.compile(r"[a-z0-9]{2,}")


def extract_text_from_bytes(filename: str, ext: str, content: bytes) -> str:
    """Extract readable UTF-8 text from an approved uploaded document."""
    ext = ext.lower()
    if ext in {".txt", ".md"}:
        text = content.decode("utf-8", errors="replace")
    elif ext == ".json":
        raw = content.decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
            text = json.dumps(parsed, indent=2, ensure_ascii=False)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON file '{filename}': {exc}") from exc
    elif ext == ".csv":
        raw = content.decode("utf-8", errors="replace")
        reader = csv.reader(io.StringIO(raw))
        rows = [" | ".join(cell.strip() for cell in row) for row in reader if any(row)]
        text = "\n".join(rows)
    elif ext == ".pdf":
        try:
            pdf = PdfReader(io.BytesIO(content))
        except Exception as exc:
            raise ValueError(f"Failed to parse PDF '{filename}': {exc}") from exc
        pages: list[str] = []
        for idx, page in enumerate(pdf.pages, start=1):
            page_text = (page.extract_text() or "").strip()
            if page_text:
                pages.append(f"[Page {idx}]\n{page_text}")
        text = "\n\n".join(pages)
    else:
        raise ValueError(f"Unsupported extension: {ext}")

    normalized = re.sub(r"\r\n?", "\n", text).strip()
    if not normalized:
        raise ValueError(f"No readable text could be extracted from '{filename}'.")
    return normalized


def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 150) -> list[str]:
    """Split document text into bounded overlapping chunks."""
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    step = max(200, chunk_size - overlap)
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start += step
    return chunks


def rank_chunks(query: str, chunks: Iterable[str], top_k: int = 4) -> list[tuple[int, str, float]]:
    """Rank chunks against a query using lightweight term-overlap scoring."""
    query_terms = set(_WORD_RE.findall((query or "").lower()))
    scored: list[tuple[int, str, float]] = []
    for idx, chunk in enumerate(chunks):
        chunk_lower = chunk.lower()
        if not query_terms:
            scored.append((idx, chunk, 1.0))
            continue
        chunk_terms = set(_WORD_RE.findall(chunk_lower))
        if not chunk_terms:
            continue
        overlap_count = len(query_terms & chunk_terms)
        score = overlap_count / max(1, len(query_terms))
        scored.append((idx, chunk, round(score, 4)))

    scored.sort(key=lambda item: (-item[2], item[0]))
    if not scored:
        return []
    # Always return at least the leading chunk if all overlap scores are 0
    return scored[:top_k]
