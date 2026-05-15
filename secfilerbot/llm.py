from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Iterator


OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-120b:nitro"

AGENT_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "secfiler_row_update",
        "strict": False,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["message", "target_form", "confidence", "rows", "missing"],
            "properties": {
                "message": {"type": "string"},
                "target_form": {"type": "string"},
                "confidence": {"enum": ["high", "medium", "low"]},
                "rows": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": True,
                    },
                },
                "missing": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "notes": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "needs_form_change": {
                    "type": "boolean",
                },
                "form_change_reason": {
                    "type": "string",
                },
                "operations": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": True,
                    },
                },
                "tool_requests": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": True,
                    },
                },
            },
        },
    },
}


class LlmUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class LlmResponse:
    content: str
    usage: dict


def resolve_model(model: str | None = None) -> str:
    return model or DEFAULT_MODEL


def call_llm(
    messages: list[dict],
    *,
    model: str | None = None,
    agent_response_format: str = "json",
    temperature: float = 0,
    max_tokens: int = 12000,
) -> LlmResponse:
    request = _request(
        messages,
        model=model,
        agent_response_format=agent_response_format,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    with _open(request, timeout=45) as response:
        data = json.loads(response.read().decode("utf-8"))

    choice = data["choices"][0]
    content = choice.get("message", {}).get("content")
    if not isinstance(content, str):
        finish_reason = choice.get("finish_reason")
        raise LlmUnavailable(f"OpenRouter returned no text content. finish_reason={finish_reason!r}")

    return LlmResponse(content=content, usage=_usage(data.get("usage")))


def stream_llm(
    messages: list[dict],
    *,
    model: str | None = None,
    agent_response_format: str = "json",
    temperature: float = 0,
    max_tokens: int = 12000,
) -> Iterator[dict]:
    request = _request(
        messages,
        model=model,
        agent_response_format=agent_response_format,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=True,
    )

    with _open(request, timeout=90) as response:
        for raw_line in response:
            for event in _stream_events(raw_line):
                if event.get("type") == "done":
                    return
                yield event


def _request(
    messages: list[dict],
    *,
    model: str | None,
    agent_response_format: str,
    temperature: float,
    max_tokens: int,
    stream: bool = False,
) -> urllib.request.Request:
    body = {
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "model": resolve_model(model),
    }
    if agent_response_format == "json":
        body["response_format"] = AGENT_RESPONSE_FORMAT
    if stream:
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}

    return urllib.request.Request(
        OPENROUTER_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {_api_key()}",
            "Content-Type": "application/json",
        },
        method="POST",
    )


def _api_key() -> str:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise LlmUnavailable("OPENROUTER_API_KEY is not set.")
    return api_key


def _open(request: urllib.request.Request, *, timeout: int):
    try:
        return urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise LlmUnavailable(f"OpenRouter request failed: {exc.code} {detail}") from exc
    except OSError as exc:
        raise LlmUnavailable(f"OpenRouter request failed: {exc}") from exc


def _stream_events(raw_line: bytes) -> list[dict]:
    line = raw_line.decode("utf-8", errors="replace").strip()
    if not line.startswith("data:"):
        return []

    payload = line.removeprefix("data:").strip()
    if payload == "[DONE]":
        return [{"type": "done"}]

    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        return []

    events = []
    usage = _usage(data.get("usage"))
    if usage:
        events.append({"type": "usage", "usage": usage})

    choices = data.get("choices") or []
    if not choices:
        return events

    delta = choices[0].get("delta", {}).get("content")
    if isinstance(delta, str) and delta:
        events.append({"type": "delta", "text": delta})
    return events


def _usage(value: object) -> dict:
    if not isinstance(value, dict):
        return {}
    return {
        "cost": value.get("cost"),
        "prompt_tokens": value.get("prompt_tokens"),
        "completion_tokens": value.get("completion_tokens"),
        "total_tokens": value.get("total_tokens"),
    }
