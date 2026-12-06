"""Unit tests for ``call_llm`` OpenRouter error handling in ``app.py`` (issue #38).

Like ``test_app_labels.py``, these tests extract ``call_llm`` from ``app.py``
via AST rather than importing the full Streamlit script, keeping them fast and
hermetic while exercising the real function body against a mocked ``OpenAI``
client.
"""

import ast
import os
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import openai

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def _load_call_llm(mock_openai_cls, secrets=None):
    """Compile and return ``call_llm`` from ``app.py`` with mocked dependencies."""
    tree = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    func = next(
        (
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "call_llm"
        ),
        None,
    )
    if func is None:
        raise AssertionError("function 'call_llm' not found in app.py")

    fake_st = types.SimpleNamespace(secrets=secrets if secrets is not None else {})
    ns = {
        "os": os,
        "st": fake_st,
        "openai": openai,
        "OpenAI": mock_openai_cls,
        "AuthenticationError": openai.AuthenticationError,
        "RateLimitError": openai.RateLimitError,
        "APIConnectionError": openai.APIConnectionError,
    }
    exec(compile(ast.Module(body=[func], type_ignores=[]), str(APP_PATH), "exec"), ns)
    return ns["call_llm"]


def _dummy_request():
    return httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")


def _dummy_response(status_code: int):
    return httpx.Response(status_code, request=_dummy_request())


class CallLlmErrorHandlingTests(unittest.TestCase):
    """Verify ``call_llm`` surfaces clear, actionable ``ValueError`` messages."""

    def test_missing_api_key_raises_clear_value_error(self):
        mock_openai = MagicMock()
        call_llm = _load_call_llm(mock_openai, secrets={})
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError) as ctx:
                call_llm("hello")
        self.assertIn("OPENROUTER_API_KEY", str(ctx.exception))
        mock_openai.assert_not_called()

    def test_authentication_error_raises_actionable_value_error(self):
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = openai.AuthenticationError(
            "User not found.",
            response=_dummy_response(401),
            body={"error": {"message": "User not found.", "code": 401}},
        )
        mock_openai = MagicMock(return_value=mock_client)
        call_llm = _load_call_llm(mock_openai)

        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-or-invalid"}, clear=True):
            with self.assertRaises(ValueError) as ctx:
                call_llm("hello")

        msg = str(ctx.exception).lower()
        self.assertIn("openrouter_api_key", msg)
        self.assertIn("invalid or revoked", msg)
        self.assertIsInstance(ctx.exception.__cause__, openai.AuthenticationError)

    def test_rate_limit_error_raises_actionable_value_error(self):
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = openai.RateLimitError(
            "Rate limit exceeded",
            response=_dummy_response(429),
            body=None,
        )
        mock_openai = MagicMock(return_value=mock_client)
        call_llm = _load_call_llm(mock_openai)

        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-or-valid"}, clear=True):
            with self.assertRaises(ValueError) as ctx:
                call_llm("hello")

        msg = str(ctx.exception).lower()
        self.assertIn("rate limit", msg)
        self.assertIsInstance(ctx.exception.__cause__, openai.RateLimitError)

    def test_api_connection_error_raises_actionable_value_error(self):
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = openai.APIConnectionError(
            request=_dummy_request(),
        )
        mock_openai = MagicMock(return_value=mock_client)
        call_llm = _load_call_llm(mock_openai)

        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-or-valid"}, clear=True):
            with self.assertRaises(ValueError) as ctx:
                call_llm("hello")

        msg = str(ctx.exception).lower()
        self.assertIn("connect", msg)
        self.assertIn("openrouter", msg)
        self.assertIsInstance(ctx.exception.__cause__, openai.APIConnectionError)

    def test_success_returns_stripped_content(self):
        mock_choice = types.SimpleNamespace(
            message=types.SimpleNamespace(content="  cleaned result \n")
        )
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = types.SimpleNamespace(
            choices=[mock_choice]
        )
        mock_openai = MagicMock(return_value=mock_client)
        call_llm = _load_call_llm(mock_openai)

        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-or-valid"}, clear=True):
            result = call_llm("hello")

        self.assertEqual(result, "cleaned result")


if __name__ == "__main__":
    unittest.main()
