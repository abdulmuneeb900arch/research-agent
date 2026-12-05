"""LLM client adapters for Google Gemini and Groq with retries, timeouts, and fallback."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any, Optional

import httpx

from app.config import Settings, redact_secrets

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS = {429, 500, 502, 503, 504}
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.DOTALL)
_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9._:/-]{2,120}$")


class LLMError(RuntimeError):
    """Raised when LLM execution fails across all permitted providers."""


class LLMProviderError(LLMError):
    """Provider-specific failure with optional HTTP status for fallback/logging."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class LLMClient:
    """Async REST client supporting Gemini and Groq with retry and fallback."""

    def __init__(
        self,
        settings: Settings,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self.settings = settings
        self._external_client = http_client

    def resolve_provider_order(self, requested: str = "auto") -> list[str]:
        pref = requested if requested != "auto" else self.settings.llm_provider
        available = self.settings.available_providers()
        if not available:
            raise LLMError(
                "No LLM API key configured. Set GEMINI_API_KEY (or gemini_api) "
                "or GROQ_API_KEY (or groq_api) in .env."
            )
        if pref in {"gemini", "groq"}:
            if pref not in available:
                raise LLMError(f"Requested LLM provider '{pref}' is not configured.")
            if requested == "auto":
                others = [p for p in available if p != pref]
                return [pref, *others]
            return [pref]
        return available

    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        provider: str = "auto",
        temperature: float = 0.2,
        json_mode: bool = False,
    ) -> tuple[str, str]:
        """Run chat completion and return (response_text, provider_used)."""
        order = self.resolve_provider_order(provider)
        errors: list[str] = []

        for prov in order:
            try:
                if prov == "gemini":
                    self._validate_model_id("gemini", self.settings.gemini_model)
                    text = await self._call_gemini(
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        temperature=temperature,
                        json_mode=json_mode,
                    )
                else:
                    self._validate_model_id("groq", self.settings.groq_model)
                    text = await self._call_groq(
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        temperature=temperature,
                        json_mode=json_mode,
                    )
                return text, prov
            except Exception as exc:
                safe_msg = redact_secrets(str(exc), self.settings.secrets_tuple)
                status = getattr(exc, "status_code", None)
                if status == 404:
                    logger.error(
                        "LLM provider '%s' model not found (HTTP 404): %s", prov, safe_msg
                    )
                else:
                    logger.warning("LLM provider '%s' failed: %s", prov, safe_msg)
                errors.append(f"{prov}: {safe_msg}")

        raise LLMError(
            "All LLM providers failed. Verify GEMINI_MODEL/GROQ_MODEL and API keys. Details: "
            + " | ".join(errors)
        )

    @staticmethod
    def _validate_model_id(provider: str, model_id: str) -> None:
        if not model_id or not _MODEL_ID_RE.match(model_id):
            raise LLMProviderError(
                f"Invalid configured model ID for '{provider}': '{model_id}'.",
                status_code=400,
            )

    async def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        provider: str = "auto",
        temperature: float = 0.1,
    ) -> tuple[dict[str, Any], str]:
        """Request JSON output and parse it defensively."""
        raw, used = await self.complete(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            provider=provider,
            temperature=temperature,
            json_mode=True,
        )
        cleaned = _FENCE_RE.sub("", raw.strip()).strip()
        try:
            data = json.loads(cleaned)
            if isinstance(data, dict):
                return data, used
        except json.JSONDecodeError:
            # Attempt substring extraction of first JSON object
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start != -1 and end > start:
                try:
                    data = json.loads(cleaned[start : end + 1])
                    if isinstance(data, dict):
                        return data, used
                except json.JSONDecodeError:
                    pass
        raise LLMError(f"Provider '{used}' returned malformed JSON.")

    async def _post_with_retries(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        max_retries: int = 2,
    ) -> dict[str, Any]:
        timeout = httpx.Timeout(self.settings.request_timeout_seconds)
        own_client = self._external_client is None
        client = self._external_client or httpx.AsyncClient(timeout=timeout)
        try:
            last_exc: Exception | None = None
            for attempt in range(max_retries + 1):
                try:
                    resp = await client.post(url, headers=headers, json=payload)
                    if resp.status_code in _RETRYABLE_STATUS and attempt < max_retries:
                        await asyncio.sleep(0.8 * (2**attempt))
                        continue
                    if resp.status_code >= 400:
                        detail = redact_secrets(resp.text[:300], self.settings.secrets_tuple)
                        if resp.status_code == 404:
                            raise LLMProviderError(
                                f"HTTP 404 (model unavailable or not found): {detail}",
                                status_code=404,
                            )
                        raise LLMProviderError(
                            f"HTTP {resp.status_code}: {detail}",
                            status_code=resp.status_code,
                        )
                    return resp.json()
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    last_exc = exc
                    if attempt < max_retries:
                        await asyncio.sleep(0.8 * (2**attempt))
                        continue
                    raise LLMError(f"Network error: {exc}") from exc
            raise LLMError(f"Request failed: {last_exc}")
        finally:
            if own_client:
                await client.aclose()

    async def _call_gemini(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        json_mode: bool,
    ) -> str:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.settings.gemini_model}:generateContent"
        )
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.settings.gemini_api_key,
        }
        generation_config: dict[str, Any] = {"temperature": temperature}
        if json_mode:
            generation_config["responseMimeType"] = "application/json"

        payload: dict[str, Any] = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": generation_config,
        }
        data = await self._post_with_retries(url, headers, payload)
        candidates = data.get("candidates") or []
        if not candidates:
            raise LLMError("Gemini returned no candidates.")
        parts = (candidates[0].get("content") or {}).get("parts") or []
        answer_parts = [
            p.get("text", "")
            for p in parts
            if isinstance(p, dict) and not p.get("thought")
        ]
        if not answer_parts:
            answer_parts = [p.get("text", "") for p in parts if isinstance(p, dict)]
        text = "".join(answer_parts).strip()
        if not text:
            raise LLMProviderError("Gemini returned empty response text.")
        return text

    async def _call_groq(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        json_mode: bool,
    ) -> str:
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.settings.groq_api_key}",
        }
        payload: dict[str, Any] = {
            "model": self.settings.groq_model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        data = await self._post_with_retries(url, headers, payload)
        choices = data.get("choices") or []
        if not choices:
            raise LLMError("Groq returned no choices.")
        message = choices[0].get("message") or {}
        text = (message.get("content") or "").strip()
        if not text:
            raise LLMError("Groq returned empty response text.")
        return text
