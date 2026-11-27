"""Calling models, in the same shape as in our own system:

- `stream_text`: a model behind an OpenAI-compatible API (LM Studio, Ollama, llama.cpp, vLLM,
  Mistral, ...). Address and key come from the environment: `TAALTOETS_URL` (default LM Studio
  on this computer) and `TAALTOETS_API_KEY`.
- `anthropic_json`: the judge (Claude) with a JSON schema as answer shape; key in
  `ANTHROPIC_API_KEY`.
"""

import json
import os
from collections.abc import AsyncIterator
from typing import Any

import httpx

#: address of the OpenAI-compatible API when TAALTOETS_URL is not set (LM Studio)
DEFAULT_URL = "http://localhost:1234/v1"
#: Anthropic's Messages API (Claude)
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"
#: one answer may take this long (seconds)
TIMEOUT_S = 600


class OnlineModelRefused(Exception):
    """In our own system: an online model where only local is allowed. Never raised here."""


async def stream_text(
    model: str,
    messages: list[dict[str, Any]],
    provider: str | None = None,
    allow_online: bool = False,
    temperature: float | None = 0.3,
    extra: dict[str, Any] | None = None,
) -> AsyncIterator[tuple[str, str]]:
    """The answer piece by piece: ("text", ...) or ("reasoning", ...), and finally
    ("usage", "<tokens_in> <tokens_out>") if the server reports it. `provider` is only a name
    (None = local server); a local server is asked to send the token usage along."""
    url = os.environ.get("TAALTOETS_URL", DEFAULT_URL).rstrip("/")
    key = os.environ.get("TAALTOETS_API_KEY", "")
    body: dict[str, Any] = {"model": model, "messages": messages, "stream": True, **(extra or {})}
    if temperature is not None:  # None: the model refuses a temperature (Claude 5.5, OpenAI)
        body["temperature"] = temperature
    if not provider:
        body["stream_options"] = {"include_usage": True}
    usage: dict[str, Any] | None = None
    async with (
        httpx.AsyncClient(timeout=TIMEOUT_S) as c,
        c.stream(
            "POST",
            f"{url}/chat/completions",
            json=body,
            headers={"Authorization": f"Bearer {key}"} if key else {},
        ) as r,
    ):
        if r.status_code >= 400:
            raise RuntimeError(f"Error code: {r.status_code} - {(await r.aread()).decode()[:500]}")
        async for line in r.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                content = delta.get("content")
                if isinstance(content, list):  # Mistral: text and reasoning as separate parts
                    for part in content:
                        if part.get("type") == "text" and part.get("text"):
                            yield "text", part["text"]
                        elif part.get("type") == "thinking":
                            for t in part.get("thinking") or []:
                                if isinstance(t, dict) and t.get("text"):
                                    yield "reasoning", t["text"]
                elif content:
                    yield "text", content
                if reasoning := delta.get("reasoning") or delta.get("reasoning_content"):
                    yield "reasoning", reasoning
    if usage:
        yield "usage", f"{usage.get('prompt_tokens') or 0} {usage.get('completion_tokens') or 0}"


async def anthropic_json(
    model: str,
    prompt: str,
    schema: dict[str, Any],
    allow_online: bool = False,
    effort: str | None = None,
    max_tokens: int = 16000,
) -> tuple[dict[str, Any], int | None, int | None]:
    """One question to Claude with a JSON schema as answer shape (`output_config.format`);
    returns (json, tokens_in, tokens_out)."""
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not key:
        raise RuntimeError("ANTHROPIC_API_KEY is missing")
    output: dict[str, Any] = {"format": {"type": "json_schema", "schema": schema}}
    if effort:
        output["effort"] = effort
    async with httpx.AsyncClient(timeout=TIMEOUT_S) as c:
        r = await c.post(
            ANTHROPIC_URL,
            headers={"x-api-key": key, "anthropic-version": ANTHROPIC_VERSION},
            json={
                "model": model,
                "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": prompt}],
                "output_config": output,
            },
        )
    if r.status_code >= 400:
        raise RuntimeError(f"Anthropic {r.status_code}: {r.text[:300]}")
    data = r.json()
    if data.get("stop_reason") in ("refusal", "max_tokens"):
        raise RuntimeError(f"Anthropic stop_reason {data['stop_reason']}")
    text = "".join(b.get("text", "") for b in data.get("content") or [] if b.get("type") == "text")
    usage = data.get("usage") or {}
    return json.loads(text), usage.get("input_tokens"), usage.get("output_tokens")
