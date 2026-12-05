"""Tests for uploaded research document extraction and chunk ranking."""

from __future__ import annotations

import pytest

from app.document_processor import chunk_text, extract_text_from_bytes, rank_chunks


def test_extract_text_formats():
    assert extract_text_from_bytes("a.txt", ".txt", b"Hello research") == "Hello research"
    assert extract_text_from_bytes("a.md", ".md", b"# Title\nBody") == "# Title\nBody"
    csv_out = extract_text_from_bytes("a.csv", ".csv", b"model,latency\nGemini,120ms")
    assert "model | latency" in csv_out
    assert "Gemini | 120ms" in csv_out

    json_out = extract_text_from_bytes("a.json", ".json", b'{"metric": "accuracy", "value": 0.94}')
    assert '"metric": "accuracy"' in json_out


def test_extract_invalid_json_raises():
    with pytest.raises(ValueError, match="Invalid JSON"):
        extract_text_from_bytes("broken.json", ".json", b"{not json")


def test_chunk_and_rank():
    text = ("Alpha beta gamma. " * 80) + ("Quantum computing error correction qubits. " * 20)
    chunks = chunk_text(text, chunk_size=400, overlap=50)
    assert len(chunks) >= 3

    ranked = rank_chunks("quantum error correction", chunks, top_k=2)
    assert len(ranked) == 2
    assert "Quantum" in ranked[0][1]
    assert ranked[0][2] >= ranked[1][2]
