"""Verify optional providers and ensure failures preserve offline results."""

import json

import httpx
import pytest

from floodr.agents.narration import narrate


@pytest.mark.parametrize(("variable", "hostname", "header", "body", "provider"), [
    ("GEMINI_API_KEY", "generativelanguage.googleapis.com", "x-goog-api-key",
     {"candidates": [{"content": {"parts": [{"text": "Rank one has two person tracks."}]}}]}, "gemini"),
    ("OPENAI_API_KEY", "api.openai.com", "authorization",
     {"choices": [{"message": {"content": "Rank one has two person tracks."}}]}, "openai"),
    ("ANTHROPIC_API_KEY", "api.anthropic.com", "x-api-key",
     {"content": [{"type": "text", "text": "Rank one has two person tracks."}]}, "anthropic"),
])
def test_only_aggregate_facts_are_sent_to_selected_provider(
    variable: str, hostname: str, header: str, body: dict, provider: str,
) -> None:
    key = "unit-test-credential"

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.host == hostname
        assert request.headers[header].removeprefix("Bearer ") == key
        assert key not in str(request.url) and key not in request.content.decode()
        assert "people_tracks" in json.dumps(json.loads(request.content))
        return httpx.Response(200, json=body)

    assert narrate([{"rank": 1, "people_tracks": 2}], enabled=True, env={variable: key},
                   transport=httpx.MockTransport(respond)) == ("Rank one has two person tracks.", provider)


def test_cloud_service_failure_keeps_rules_and_never_follows_redirects() -> None:
    calls = []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        return httpx.Response(307, headers={"location": "https://example.invalid/"})
    transport = httpx.MockTransport(respond)
    env = {"GEMINI_API_KEY": "fake-test-key"}
    assert narrate([{"rank": 1}], enabled=False, env=env, transport=transport) == (None, "rules")
    assert not calls
    result = narrate([{"rank": 1}], enabled=True, env=env, transport=transport)
    assert result == (None, "rules (provider unavailable)")
    assert calls == ["generativelanguage.googleapis.com"]
