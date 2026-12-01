"""Optional provider narration of aggregate facts with a deterministic fallback."""

import json
import os
import re
from collections.abc import Mapping
from typing import Any

import httpx

_MAX_RESPONSE_BYTES = 32 * 1024


def _text(body: dict[str, Any], provider: str) -> str:
    if provider == "gemini":
        parts = body["candidates"][0]["content"]["parts"]
        return " ".join(part["text"] for part in parts if "text" in part and not part.get("thought"))
    if provider == "openai":
        return body["choices"][0]["message"]["content"]
    return " ".join(part["text"] for part in body["content"] if part.get("type") == "text")


def narrate(
    facts: list[dict[str, object]], *, enabled: bool, env: Mapping[str, str] | None = None,
    transport: httpx.BaseTransport | None = None,
) -> tuple[str | None, str]:
    """Send bounded, de-identified aggregates to a fixed provider endpoint."""
    if not enabled or not facts:
        return None, "rules"
    settings = os.environ if env is None else env
    gemini = settings.get("GEMINI_API_KEY") or settings.get("GOOGLE_API_KEY")
    openai = settings.get("OPENAI_API_KEY")
    anthropic = settings.get("ANTHROPIC_API_KEY")
    prompt = (
        "Summarize the supplied flood response rankings in at most two plain-text sentences. "
        "Use only the supplied numbers and ranks. Do not add instructions or infer casualties. "
        + json.dumps(facts[:10], allow_nan=False)
    )
    if gemini:
        provider = "gemini"
        model = settings.get("FLOODR_GEMINI_MODEL", "gemini-3.5-flash-lite")
        if re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,99}", model) is None:
            return None, "rules"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        headers = {"x-goog-api-key": gemini}
        body = {"contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"maxOutputTokens": 640}}
    elif openai:
        provider = "openai"
        url = "https://api.openai.com/v1/chat/completions"
        headers = {"Authorization": f"Bearer {openai}"}
        body = {"model": "gpt-4.1-mini", "max_completion_tokens": 160,
                "messages": [{"role": "user", "content": prompt}]}
    elif anthropic:
        provider = "anthropic"
        url = "https://api.anthropic.com/v1/messages"
        headers = {"x-api-key": anthropic, "anthropic-version": "2023-06-01"}
        body = {"model": "claude-haiku-4-5-20251001", "max_tokens": 160,
                "messages": [{"role": "user", "content": prompt}]}
    else:
        return None, "rules"

    try:
        with httpx.Client(timeout=5, trust_env=False, follow_redirects=False, transport=transport) as client:
            with client.stream("POST", url, headers=headers, json=body) as result:
                result.raise_for_status()
                payload = bytearray()
                for chunk in result.iter_bytes(chunk_size=4096):
                    payload.extend(chunk)
                    if len(payload) > _MAX_RESPONSE_BYTES:
                        return None, "rules (provider response exceeded the limit)"
        text = " ".join(_text(json.loads(payload), provider).split())
        if text and all(key not in text for key in (gemini, openai, anthropic) if key):
            return text[:600], provider
    except (httpx.HTTPError, ValueError, TypeError, KeyError, IndexError, AttributeError):
        pass
    return None, "rules (provider unavailable)"
