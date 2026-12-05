"""Tavily web search adapter and SSRF-safe public URL evidence fetcher."""

from __future__ import annotations

import asyncio
import logging
import re
from html.parser import HTMLParser
from typing import Any, Optional
from urllib.parse import urljoin, urlparse

import httpx

from app.config import Settings, redact_secrets
from app.security import validate_public_url

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS = {429, 500, 502, 503, 504}
_MAX_FETCH_BYTES = 512_000


class SearchError(RuntimeError):
    """Raised when web search fails."""


class _HTMLTextExtractor(HTMLParser):
    """Minimal safe HTML-to-text extractor skipping script/style tags."""

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in {"script", "style", "noscript", "svg"}:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style", "noscript", "svg"} and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            stripped = data.strip()
            if stripped:
                self._chunks.append(stripped)

    def text(self) -> str:
        joined = " ".join(self._chunks)
        return re.sub(r"\s+", " ", joined).strip()


class SearchClient:
    """Tavily search client with SSRF-guarded URL validation and safe page fetch."""

    def __init__(
        self,
        settings: Settings,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self.settings = settings
        self._external_client = http_client

    async def search(
        self,
        query: str,
        max_results: int = 5,
        search_depth: str = "basic",
        allowed_domains: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Execute a Tavily web search and return validated public results."""
        if not self.settings.tavily_api_key:
            raise SearchError(
                "Tavily API key is not configured. Set TAVILY_API_KEY (or tavliy_api) in .env."
            )

        payload: dict[str, Any] = {
            "api_key": self.settings.tavily_api_key,
            "query": query,
            "search_depth": search_depth,
            "max_results": max(1, min(10, max_results)),
            "include_answer": False,
            "include_raw_content": False,
        }
        if allowed_domains:
            payload["include_domains"] = allowed_domains

        timeout = httpx.Timeout(self.settings.request_timeout_seconds)
        own_client = self._external_client is None
        client = self._external_client or httpx.AsyncClient(timeout=timeout)
        try:
            data: dict[str, Any] | None = None
            for attempt in range(3):
                try:
                    resp = await client.post("https://api.tavily.com/search", json=payload)
                    if resp.status_code in _RETRYABLE_STATUS and attempt < 2:
                        await asyncio.sleep(0.6 * (2**attempt))
                        continue
                    if resp.status_code >= 400:
                        detail = redact_secrets(resp.text[:300], self.settings.secrets_tuple)
                        raise SearchError(f"Tavily HTTP {resp.status_code}: {detail}")
                    data = resp.json()
                    break
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    if attempt < 2:
                        await asyncio.sleep(0.6 * (2**attempt))
                        continue
                    raise SearchError(f"Tavily request error: {exc}") from exc

            raw_results = (data or {}).get("results") or []
            validated: list[dict[str, Any]] = []
            for item in raw_results:
                if not isinstance(item, dict):
                    continue
                url = (item.get("url") or "").strip()
                ok, reason = validate_public_url(
                    url, resolve_dns=False, allowed_domains=allowed_domains or None
                )
                if not ok:
                    logger.info("Skipping search result URL (%s): %s", reason, url)
                    continue
                validated.append(
                    {
                        "title": (item.get("title") or urlparse(url).netloc).strip(),
                        "url": url,
                        "content": (item.get("content") or "").strip(),
                        "score": item.get("score"),
                        "domain": urlparse(url).netloc.lower(),
                    }
                )
            return validated
        finally:
            if own_client:
                await client.aclose()

    async def fetch_url_excerpt(
        self,
        url: str,
        allowed_domains: list[str] | None = None,
        max_chars: int = 2500,
    ) -> str:
        """Safely fetch a public URL's text content with full SSRF and redirect validation."""
        ok, reason = validate_public_url(url, resolve_dns=True, allowed_domains=allowed_domains)
        if not ok:
            raise ValueError(f"Blocked URL fetch: {reason}")

        timeout = httpx.Timeout(min(15.0, self.settings.request_timeout_seconds))
        own_client = self._external_client is None
        client = self._external_client or httpx.AsyncClient(timeout=timeout, follow_redirects=False)
        current_url = url
        try:
            for _ in range(3):
                resp = await client.get(
                    current_url,
                    headers={"User-Agent": "AI-Research-Agent/1.0 (+public-research)"},
                )
                if resp.status_code in {301, 302, 303, 307, 308}:
                    location = resp.headers.get("location")
                    if not location:
                        return ""
                    next_url = urljoin(current_url, location)
                    ok_redir, redir_reason = validate_public_url(
                        next_url, resolve_dns=True, allowed_domains=allowed_domains
                    )
                    if not ok_redir:
                        raise ValueError(f"Blocked redirect target: {redir_reason}")
                    current_url = next_url
                    continue

                if resp.status_code >= 400:
                    return ""

                content_type = (resp.headers.get("content-type") or "").lower()
                if not any(ct in content_type for ct in ("text/html", "text/plain", "application/json")):
                    return ""

                raw = resp.content[:_MAX_FETCH_BYTES].decode("utf-8", errors="replace")
                if "text/html" in content_type:
                    parser = _HTMLTextExtractor()
                    parser.feed(raw)
                    return parser.text()[:max_chars]
                return re.sub(r"\s+", " ", raw).strip()[:max_chars]
            return ""
        finally:
            if own_client:
                await client.aclose()
