"""
LLM client — thin async wrapper around DeepSeek (OpenAI-compatible API).

Design:
  - Uses httpx directly (no LangChain dependency for the client itself)
    so we control retry logic, timeouts, and streaming precisely.
  - Singleton AsyncClient per process (keeps the connection pool alive).
  - Supports both regular (collect full response) and streaming (yield chunks).
  - Provider is controlled by Settings.llm_provider:
      "deepseek"  → DeepSeek Chat API  (default)
      "openai"    → OpenAI  (uses openai_api_key / standard endpoint)
  - Both providers speak the same OpenAI-compatible JSON protocol,
    so only the base_url and api_key differ.
"""

from __future__ import annotations

import asyncio
import json
import threading
from typing import AsyncIterator

import httpx

from src.core.config import get_settings
from src.core.exceptions import LLMError
from src.utils.logger import get_logger

logger = get_logger(__name__)

_client: httpx.AsyncClient | None = None
_client_lock = threading.Lock()


def _get_client() -> httpx.AsyncClient:
    global _client
    if _client is None:
        with _client_lock:
            if _client is None:
                cfg = get_settings()
                _client = httpx.AsyncClient(
                    timeout=httpx.Timeout(cfg.llm.timeout_seconds),
                    limits=httpx.Limits(max_connections=20),
                )
    return _client


def _build_headers() -> dict[str, str]:
    cfg = get_settings()
    if cfg.llm_provider == "openai":
        return {
            "Authorization": f"Bearer {cfg.openai_api_key}",
            "Content-Type": "application/json",
        }
    return {
        "Authorization": f"Bearer {cfg.deepseek_api_key}",
        "Content-Type": "application/json",
    }


def _build_base_url() -> str:
    cfg = get_settings()
    if cfg.llm_provider == "openai":
        return "https://api.openai.com"
    return cfg.deepseek_base_url


def _build_model() -> str:
    cfg = get_settings()
    if cfg.llm_provider == "openai":
        return "gpt-4o-mini"
    return cfg.deepseek_model


async def chat_complete(
    messages: list[dict],
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> str:
    """
    Non-streaming chat completion. Returns the full assistant message text.
    """
    cfg = get_settings()
    llm_cfg = cfg.llm
    payload = {
        "model": _build_model(),
        "messages": messages,
        "temperature": temperature if temperature is not None else llm_cfg.temperature,
        "max_tokens": max_tokens if max_tokens is not None else llm_cfg.max_output_tokens,
        "stream": False,
    }

    for attempt in range(llm_cfg.max_retries + 1):
        try:
            resp = await _get_client().post(
                f"{_build_base_url()}/v1/chat/completions",
                headers=_build_headers(),
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"]
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code in {429, 500, 502, 503} and attempt < llm_cfg.max_retries:
                await asyncio.sleep(2 ** attempt)
                continue
            raise LLMError(f"LLM API error {exc.response.status_code}: {exc.response.text}") from exc
        except Exception as exc:
            if attempt < llm_cfg.max_retries:
                await asyncio.sleep(2 ** attempt)
                continue
            raise LLMError(f"LLM request failed: {exc}") from exc

    raise LLMError("LLM max retries exceeded")


async def chat_stream(
    messages: list[dict],
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> AsyncIterator[str]:
    """
    Streaming chat completion. Yields text delta chunks as they arrive.
    Uses SSE (text/event-stream) protocol.
    """
    cfg = get_settings()
    llm_cfg = cfg.llm
    payload = {
        "model": _build_model(),
        "messages": messages,
        "temperature": temperature if temperature is not None else llm_cfg.temperature,
        "max_tokens": max_tokens if max_tokens is not None else llm_cfg.max_output_tokens,
        "stream": True,
    }

    async with _get_client().stream(
        "POST",
        f"{_build_base_url()}/v1/chat/completions",
        headers=_build_headers(),
        json=payload,
    ) as resp:
        try:
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise LLMError(f"LLM stream error {exc.response.status_code}") from exc

        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            payload_str = line[6:]
            if payload_str.strip() == "[DONE]":
                break
            try:
                chunk = json.loads(payload_str)
                delta = chunk["choices"][0].get("delta", {}).get("content")
                if delta:
                    yield delta
            except (json.JSONDecodeError, KeyError):
                continue
