import httpx
import pytest
from unittest.mock import MagicMock
from openai import AuthenticationError, RateLimitError, APIConnectionError

import app


def _status_error(cls, status):
    request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    return cls("boom", response=httpx.Response(status, request=request), body=None)


def _connection_error():
    request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    return APIConnectionError(request=request)


@pytest.mark.parametrize(
    "error, expected",
    [
        (_status_error(AuthenticationError, 401), "key was rejected"),
        (_status_error(RateLimitError, 429), "rate limit"),
        (_connection_error(), "Could not reach OpenRouter"),
    ],
)
def test_call_llm_gives_clear_message(monkeypatch, error, expected):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    fake_client = MagicMock()
    fake_client.chat.completions.create.side_effect = error
    monkeypatch.setattr(app, "OpenAI", lambda **kwargs: fake_client)
    with pytest.raises(ValueError, match=expected):
        app.call_llm("hello")


def test_call_llm_missing_key_still_raises(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ValueError, match="not found"):
        app.call_llm("hello")