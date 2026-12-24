"""Unit tests for immediate Gemini 3.8-flash -> 3.6-flash quota fallback."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import errors as genai_errors

from dataset_pipeline.exceptions import LLMAPIError
from dataset_pipeline.llm_client import GeminiClient
from dataset_pipeline.step5a_oracle_gen import GeminiOracleRunner


def _make_api_error(code: int, status: str, message: str) -> genai_errors.APIError:
    """Build a google-genai APIError carrying code, status, and message."""
    payload = {"error": {"code": code, "status": status, "message": message}}
    return genai_errors.APIError(code, payload)


def _make_response(text: str, in_tok: int = 100, out_tok: int = 20) -> object:
    """Build a lightweight fake SDK response with usage_metadata."""
    return SimpleNamespace(
        text=text,
        usage_metadata=SimpleNamespace(
            prompt_token_count=in_tok,
            candidates_token_count=out_tok,
            thoughts_token_count=0,
        ),
    )


def test_immediate_downgrade_from_3_8_to_3_6_on_429_and_sticky(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """429 quota error on gemini-3.8-flash switches immediately to 3.6-flash with zero sleep."""
    called_models: list[str] = []
    sleep_calls: list[float] = []

    def _fake_generate_content(*, model: str, contents: str, config: Any) -> object:
        del contents, config
        called_models.append(model)
        if model == "gemini-3.8-flash":
            raise _make_api_error(429, "RESOURCE_EXHAUSTED", "Daily quota exceeded")
        return _make_response("OK_FROM_3_6")

    client = GeminiClient(api_key="test-key", max_retries=3)
    monkeypatch.setattr(client._client.models, "generate_content", _fake_generate_content)
    monkeypatch.setattr("dataset_pipeline.llm_client.time.sleep", sleep_calls.append)

    runner = GeminiOracleRunner(client=client, model_id="gemini-3.8-flash")
    assert runner.model_name == "gemini-3.8-flash"

    out1 = runner.run("sys", "user1", max_tokens=64)
    out2 = runner.run("sys", "user2", max_tokens=64)

    assert out1 == "OK_FROM_3_6"
    assert out2 == "OK_FROM_3_6"
    assert runner.model_name == "gemini-3.6-flash"
    # First call tried 3.8 -> immediately fell back to 3.6; second call went directly to 3.6.
    assert called_models == ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.6-flash"]
    assert sleep_calls == []
    assert client.budget.summary().calls == 2


def test_transient_503_retries_same_model_without_downgrade(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """503 server error retries gemini-3.8-flash and does not trigger quota downgrade."""
    called_models: list[str] = []
    sleep_calls: list[float] = []

    def _fake_generate_content(*, model: str, contents: str, config: Any) -> object:
        del contents, config
        called_models.append(model)
        if len(called_models) == 1:
            raise _make_api_error(503, "UNAVAILABLE", "Temporary backend overload")
        return _make_response("OK_FROM_3_8")

    client = GeminiClient(api_key="test-key", max_retries=3)
    monkeypatch.setattr(client._client.models, "generate_content", _fake_generate_content)
    monkeypatch.setattr("dataset_pipeline.llm_client.time.sleep", sleep_calls.append)

    out = client.generate_text("gemini-3.8-flash", "sys", "user")

    assert out == "OK_FROM_3_8"
    assert client.resolve_model("gemini-3.8-flash") == "gemini-3.8-flash"
    assert called_models == ["gemini-3.8-flash", "gemini-3.8-flash"]
    assert len(sleep_calls) == 1


def test_fallback_model_quota_exhaustion_raises_after_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When both 3.8-flash and 3.6-flash hit 429, fallback retries then raises LLMAPIError."""
    called_models: list[str] = []
    sleep_calls: list[float] = []

    def _fake_generate_content(*, model: str, contents: str, config: Any) -> object:
        del contents, config
        called_models.append(model)
        raise _make_api_error(429, "RESOURCE_EXHAUSTED", "Quota exhausted")

    client = GeminiClient(api_key="test-key", max_retries=2)
    monkeypatch.setattr(client._client.models, "generate_content", _fake_generate_content)
    monkeypatch.setattr("dataset_pipeline.llm_client.time.sleep", sleep_calls.append)

    with pytest.raises(LLMAPIError, match="gemini-3.6-flash"):
        client.generate_text("gemini-3.8-flash", "sys", "user")

    # 1 attempt on 3.8 -> instant downgrade -> 2 retry attempts on 3.6 (1 sleep between them).
    assert called_models == ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.6-flash"]
    assert len(sleep_calls) == 1
