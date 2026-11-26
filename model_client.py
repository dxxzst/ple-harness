"""Model client: OpenAI-compatible chat completions over HTTP.

Reads the model endpoint, key and model name ONLY from environment
variables. Nothing secret is ever written to a file by this module.

Resolution order (first set variable wins):
- base URL: ``MODEL_BASE_URL``, then ``OPENAI_BASE_URL``
- API key: ``MODEL_API_KEY``, then ``OPENAI_API_KEY``
- model name: ``MODEL_NAME`` (required)

The base URL is expected to end in ``/v1`` (the evaluator injects it that
way); ``/chat/completions`` is appended to it.
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any

import httpx

# One retry after a transient failure, then the error surfaces to the caller.
RETRY_WAIT_SEC = 5
# Long enough for a reasoning model to answer; the egress proxy closes an
# idle connection after 30 minutes.
REQUEST_TIMEOUT_SEC = 1740


class ModelError(RuntimeError):
    """Raised when the model endpoint answers with an error or is unreachable."""


def _env(*names: str) -> str | None:
    """Returns the first set, non-empty environment variable among `names`."""
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return None


class ModelClient:
    """A small async client for one OpenAI-compatible chat endpoint."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
    ):
        base_url = base_url or _env("MODEL_BASE_URL", "OPENAI_BASE_URL")
        api_key = api_key or _env("MODEL_API_KEY", "OPENAI_API_KEY")
        model = model or os.environ.get("MODEL_NAME")
        if not base_url:
            raise ModelError("no model base URL: set MODEL_BASE_URL")
        if not api_key:
            raise ModelError("no model API key: set MODEL_API_KEY")
        if not model:
            raise ModelError("no model name: set MODEL_NAME")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.model = model
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(REQUEST_TIMEOUT_SEC),
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
            )
        return self._client

    async def close(self) -> None:
        """Closes the underlying HTTP client, if one was created."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
        max_output_tokens: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Sends one chat-completions request and returns the first choice.

        The returned dict has ``content`` (str or None), ``tool_calls`` (a
        list of ``{"id", "name", "arguments"}`` dicts, possibly empty),
        ``finish_reason`` and ``usage`` (a dict of token counts, possibly
        empty). Retries once after a transient network error; any other
        failure raises :class:`ModelError`.
        """
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice or "auto"
        if max_output_tokens is not None:
            payload["max_completion_tokens"] = max_output_tokens
        if extra:
            payload.update(extra)

        client = await self._get_client()
        last_exc: Exception | None = None
        for attempt in (0, 1):
            try:
                response = await client.post(
                    self.url, content=json.dumps(payload)
                )
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                last_exc = exc
                if attempt == 0:
                    await asyncio.sleep(RETRY_WAIT_SEC)
                    continue
                raise ModelError(
                    f"model request failed after a retry: {exc}"
                ) from exc
            if response.status_code == 200:
                return _parse_choice(response.json())
            if response.status_code in (408, 409, 429) or response.status_code >= 500:
                last_exc = ModelError(
                    f"model endpoint HTTP {response.status_code}:"
                    f" {response.text[:500]!r}"
                )
                if attempt == 0:
                    await asyncio.sleep(RETRY_WAIT_SEC)
                    continue
                raise last_exc
            raise ModelError(
                f"model endpoint HTTP {response.status_code}:"
                f" {response.text[:500]!r}"
            )
        raise ModelError(f"model request failed: {last_exc}")


def _parse_choice(body: dict[str, Any]) -> dict[str, Any]:
    """Extracts the first choice of a chat-completions response body."""
    try:
        message = body["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ModelError(f"model reply has no choices: {str(body)[:500]!r}") from exc
    tool_calls = []
    for call in message.get("tool_calls") or []:
        fn = call.get("function") or {}
        tool_calls.append({
            "id": call.get("id") or "",
            "name": fn.get("name") or "",
            "arguments": fn.get("arguments") or "{}",
        })
    usage = body.get("usage") or {}
    return {
        "content": message.get("content"),
        "tool_calls": tool_calls,
        "finish_reason": body["choices"][0].get("finish_reason"),
        "usage": {
            "input_tokens": int(usage.get("prompt_tokens") or 0),
            "output_tokens": int(usage.get("completion_tokens") or 0),
            "cache_read_tokens": int(
                (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            ),
        },
    }
