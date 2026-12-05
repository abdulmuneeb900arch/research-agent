"""Application configuration and secret-safe logging."""

from __future__ import annotations

import logging
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"


_SECRET_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"gsk_[0-9A-Za-z]{20,}"),
    re.compile(r"tvly-[0-9A-Za-z_-]{12,}"),
]


def redact_secrets(text: str, extra_secrets: tuple[str, ...] = ()) -> str:
    """Redact API keys and known secrets from log or error text."""
    if not text:
        return text
    masked = text
    for secret in extra_secrets:
        if secret and len(secret) >= 6:
            masked = masked.replace(secret, "[REDACTED]")
    for pattern in _SECRET_PATTERNS:
        masked = pattern.sub("[REDACTED_KEY]", masked)
    return masked


class SecretRedactingFilter(logging.Filter):
    """Logging filter that strips configured secrets from log records."""

    def __init__(self, secrets: tuple[str, ...]) -> None:
        super().__init__()
        self._secrets = tuple(s for s in secrets if s)

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg, self._secrets)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    redact_secrets(a, self._secrets) if isinstance(a, str) else a
                    for a in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: redact_secrets(v, self._secrets) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
        return True


def _bounded_float(raw: str | None, default: float, low: float, high: float) -> float:
    try:
        val = float(raw) if raw is not None else default
    except ValueError:
        return default
    return max(low, min(high, val))


def _bounded_int(raw: str | None, default: int, low: int, high: int) -> int:
    try:
        val = int(raw) if raw is not None else default
    except ValueError:
        return default
    return max(low, min(high, val))


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables."""

    gemini_api_key: str = field(repr=False)
    groq_api_key: str = field(repr=False)
    tavily_api_key: str = field(repr=False)
    llm_provider: str
    gemini_model: str
    groq_model: str
    app_host: str
    app_port: int
    database_path: Path
    log_level: str
    request_timeout_seconds: float
    max_upload_bytes: int
    cors_origins: list[str]
    is_serverless: bool = False
    execution_mode: str = "background"

    @property
    def secrets_tuple(self) -> tuple[str, ...]:
        return (self.gemini_api_key, self.groq_api_key, self.tavily_api_key)

    def available_providers(self) -> list[str]:
        providers: list[str] = []
        if self.gemini_api_key:
            providers.append("gemini")
        if self.groq_api_key:
            providers.append("groq")
        return providers

    def has_tavily(self) -> bool:
        return bool(self.tavily_api_key)


def load_settings() -> Settings:
    """Load settings from environment variables (supports standard and local key names)."""
    load_dotenv(BASE_DIR / ".env", override=False)

    gemini_key = (os.getenv("GEMINI_API_KEY") or os.getenv("gemini_api") or "").strip()
    groq_key = (os.getenv("GROQ_API_KEY") or os.getenv("groq_api") or "").strip()
    tavily_key = (
        os.getenv("TAVILY_API_KEY")
        or os.getenv("tavliy_api")
        or os.getenv("tavily_api")
        or ""
    ).strip()

    provider = (os.getenv("LLM_PROVIDER") or "auto").strip().lower()
    if provider not in {"auto", "gemini", "groq"}:
        provider = "auto"

    is_serverless = bool(os.getenv("VERCEL") or os.getenv("VERCEL_ENV") or os.getenv("AWS_LAMBDA_FUNCTION_NAME"))
    exec_mode_raw = (os.getenv("EXECUTION_MODE") or "").strip().lower()
    if exec_mode_raw in {"inline", "background"}:
        execution_mode = exec_mode_raw
    else:
        execution_mode = "inline" if is_serverless else "background"

    db_env = (os.getenv("DATABASE_PATH") or "").strip()
    if db_env:
        db_path = Path(db_env)
        if not db_path.is_absolute():
            db_path = (BASE_DIR / db_path).resolve()
    elif is_serverless:
        db_path = Path(tempfile.gettempdir()) / "research_agent.db"
    else:
        db_path = (BASE_DIR / "data" / "research_agent.db").resolve()

    max_mb = _bounded_int(os.getenv("MAX_UPLOAD_MB"), 10, 1, 50)
    cors_raw = (os.getenv("CORS_ORIGINS") or "").strip()
    cors_origins = [o.strip() for o in cors_raw.split(",") if o.strip()]

    gemini_model = (os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip()
    if gemini_model.startswith("models/"):
        gemini_model = gemini_model[len("models/") :]
    groq_model = (os.getenv("GROQ_MODEL") or DEFAULT_GROQ_MODEL).strip()

    return Settings(
        gemini_api_key=gemini_key,
        groq_api_key=groq_key,
        tavily_api_key=tavily_key,
        llm_provider=provider,
        gemini_model=gemini_model,
        groq_model=groq_model,
        app_host=(os.getenv("APP_HOST") or "127.0.0.1").strip(),
        app_port=_bounded_int(os.getenv("APP_PORT") or os.getenv("PORT"), 8000, 1, 65535),
        database_path=db_path,
        log_level=(os.getenv("LOG_LEVEL") or "INFO").strip().upper(),
        request_timeout_seconds=_bounded_float(
            os.getenv("REQUEST_TIMEOUT_SECONDS"), 30.0, 5.0, 120.0
        ),
        max_upload_bytes=max_mb * 1024 * 1024,
        cors_origins=cors_origins,
        is_serverless=is_serverless,
        execution_mode=execution_mode,
    )


def configure_logging(settings: Settings) -> None:
    """Configure application logging with secret redaction."""
    level = getattr(logging, settings.log_level, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    redactor = SecretRedactingFilter(settings.secrets_tuple)
    root_logger = logging.getLogger()
    for handler in root_logger.handlers:
        handler.addFilter(redactor)
