"""Pydantic schemas for the Autonomous AI Research Agent."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator


ResearchDepth = Literal["quick", "standard", "deep"]
ProviderChoice = Literal["auto", "gemini", "groq"]
SessionStatus = Literal[
    "queued",
    "planning",
    "searching",
    "gathering",
    "analyzing",
    "synthesizing",
    "completed",
    "failed",
]


class InlineDocumentInput(BaseModel):
    """Optional inline document text for stateless/serverless research runs."""

    doc_id: str = Field(..., min_length=1, max_length=100)
    filename: str = Field(..., min_length=1, max_length=120)
    text: str = Field(..., min_length=1, max_length=250_000)


class ResearchRequest(BaseModel):
    """Input payload to start a new research task."""

    question: str = Field(..., min_length=3, max_length=2000)
    depth: ResearchDepth = "standard"
    provider: ProviderChoice = "auto"
    use_web_search: bool = True
    document_ids: list[str] = Field(default_factory=list, max_length=20)
    inline_documents: list[InlineDocumentInput] = Field(default_factory=list, max_length=20)
    allowed_domains: list[str] = Field(default_factory=list, max_length=20)

    @field_validator("question")
    @classmethod
    def strip_question(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 3:
            raise ValueError("Research question must be at least 3 characters.")
        return cleaned

    @field_validator("allowed_domains")
    @classmethod
    def clean_domains(cls, domains: list[str]) -> list[str]:
        cleaned: list[str] = []
        for domain in domains:
            d = domain.strip().lower().lstrip(".")
            if d and " " not in d and "/" not in d and ":" not in d:
                cleaned.append(d)
        return cleaned


class FollowUpRequest(BaseModel):
    """Follow-up question grounded in an existing research session."""

    question: str = Field(..., min_length=2, max_length=2000)
    provider: ProviderChoice = "auto"
    session_context: Optional["ResearchSession"] = None

    @field_validator("question")
    @classmethod
    def strip_question(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("Follow-up question must be at least 2 characters.")
        return cleaned


class ResearchPlan(BaseModel):
    """Structured research plan generated before searching."""

    objective: str
    sub_questions: list[str] = Field(default_factory=list)
    search_queries: list[str] = Field(default_factory=list)
    document_focus: str = ""


class SourceEvidence(BaseModel):
    """Normalized evidence item from web search or uploaded document."""

    citation_id: str
    title: str
    url: Optional[str] = None
    source_type: Literal["web", "document"]
    origin: str
    snippet: str
    excerpt: str
    score: Optional[float] = None
    retrieved_at: str


class AnalysisInsights(BaseModel):
    """Cross-source synthesis comparing facts, interpretations, contradictions, and gaps."""

    facts: list[str] = Field(default_factory=list)
    interpretations: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    knowledge_gaps: list[str] = Field(default_factory=list)
    confidence_note: str = ""


class ExecutionStep(BaseModel):
    """Status event emitted during research execution."""

    stage: str
    message: str
    timestamp: str


class FollowUpEntry(BaseModel):
    """Follow-up Q&A turn attached to a research session."""

    id: str
    question: str
    answer_markdown: str
    citations_used: list[str] = Field(default_factory=list)
    created_at: str


class UploadedDocument(BaseModel):
    """Metadata and extracted text summary for an uploaded research document."""

    doc_id: str
    filename: str
    file_type: str
    size_bytes: int
    char_count: int
    chunk_count: int
    preview: str
    created_at: str
    extracted_text: Optional[str] = None


class ResearchSession(BaseModel):
    """Full state of a research run."""

    session_id: str
    question: str
    depth: ResearchDepth
    status: SessionStatus
    progress_pct: int = Field(ge=0, le=100)
    provider_used: Optional[str] = None
    use_web_search: bool = True
    document_ids: list[str] = Field(default_factory=list)
    allowed_domains: list[str] = Field(default_factory=list)
    plan: Optional[ResearchPlan] = None
    sources: list[SourceEvidence] = Field(default_factory=list)
    analysis: Optional[AnalysisInsights] = None
    report_markdown: str = ""
    steps: list[ExecutionStep] = Field(default_factory=list)
    followups: list[FollowUpEntry] = Field(default_factory=list)
    error: Optional[str] = None
    created_at: str
    updated_at: str
