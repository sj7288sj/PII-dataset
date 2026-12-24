"""Gemini API wrapper with real-time token tracking, hard budget guard, and retries."""

import os
import random
import threading
import time
from typing import TypeVar

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel

from dataset_pipeline.config import (
    DEFAULT_MODEL_PRICING_PER_1M,
    GEMINI_MODEL_QUOTA_FALLBACKS,
    LLM_API_MAX_RETRIES,
    MAX_API_BUDGET_USD,
    MODEL_PRICING_PER_1M,
)
from dataset_pipeline.exceptions import BudgetExceededError, ConfigurationError, LLMAPIError
from dataset_pipeline.logging_utils import get_pipeline_logger
from dataset_pipeline.schemas import APIUsageSummary

LOGGER = get_pipeline_logger(__name__)
TModel = TypeVar("TModel", bound=BaseModel)


class BudgetTracker:
    """Tracks cumulative token usage and enforces a hard USD spending ceiling."""

    def __init__(self, max_budget_usd: float = MAX_API_BUDGET_USD) -> None:
        self._lock = threading.Lock()
        self._max_budget_usd = max_budget_usd
        self._calls = 0
        self._input_tokens = 0
        self._output_tokens = 0
        self._thought_tokens = 0
        self._estimated_cost_usd = 0.0

    def check_budget(self) -> None:
        """Abort before issuing a new API call if spending reached the hard cap."""
        with self._lock:
            if self._estimated_cost_usd >= self._max_budget_usd:
                raise BudgetExceededError(
                    f"Cumulative API cost (${self._estimated_cost_usd:.4f}) reached "
                    f"hard cap (${self._max_budget_usd:.2f})."
                )

    def record(
        self,
        model_id: str,
        input_tokens: int,
        output_tokens: int,
        thought_tokens: int = 0,
    ) -> float:
        """Add call token counts and update estimated USD spend."""
        in_rate, out_rate = MODEL_PRICING_PER_1M.get(model_id, DEFAULT_MODEL_PRICING_PER_1M)
        billed_out = output_tokens + thought_tokens
        call_cost = (input_tokens / 1_000_000.0) * in_rate + (billed_out / 1_000_000.0) * out_rate
        with self._lock:
            self._calls += 1
            self._input_tokens += input_tokens
            self._output_tokens += output_tokens
            self._thought_tokens += thought_tokens
            self._estimated_cost_usd += call_cost
        return call_cost

    def summary(self) -> APIUsageSummary:
        """Return an immutable APIUsageSummary snapshot."""
        with self._lock:
            return APIUsageSummary(
                calls=self._calls,
                input_tokens=self._input_tokens,
                output_tokens=self._output_tokens,
                thought_tokens=self._thought_tokens,
                estimated_cost_usd=round(self._estimated_cost_usd, 6),
            )


def _extract_usage(response: object) -> tuple[int, int, int]:
    """Safely extract (input_tokens, output_tokens, thought_tokens) from SDK response."""
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return 0, 0, 0
    in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
    out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
    think_tok = int(getattr(usage, "thoughts_token_count", 0) or 0)
    return in_tok, out_tok, think_tok


def _build_gen_config(
    model: str,
    system_prompt: str,
    temperature: float,
    max_output_tokens: int,
    thinking_budget: int | None,
    response_schema: type[BaseModel] | None = None,
    seed: int | None = None,
) -> types.GenerateContentConfig:
    """Build a google-genai GenerateContentConfig with optional thinking cap and JSON schema."""
    kwargs: dict[str, object] = {
        "system_instruction": system_prompt,
        "temperature": temperature,
        "max_output_tokens": max_output_tokens,
    }
    if seed is not None:
        kwargs["seed"] = seed
    if thinking_budget is not None and "lite" not in model.lower():
        kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=thinking_budget)
    if response_schema is not None:
        kwargs["response_mime_type"] = "application/json"
        kwargs["response_schema"] = response_schema
    return types.GenerateContentConfig(**kwargs)  # type: ignore[arg-type]


def _is_quota_exceeded_error(exc: Exception) -> bool:
    """Return True when an API exception indicates quota/rate-limit exhaustion."""
    if getattr(exc, "code", None) == 429:
        return True
    status = str(getattr(exc, "status", "") or "").upper()
    if "RESOURCE_EXHAUSTED" in status:
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in ("resource_exhausted", "quota", "rate limit"))


class GeminiClient:
    """Thin, PII-safe Gemini Developer API client with quota fallback, retries, and budget cap."""

    def __init__(
        self,
        api_key: str | None = None,
        max_budget_usd: float = MAX_API_BUDGET_USD,
        max_retries: int = LLM_API_MAX_RETRIES,
        quota_fallbacks: dict[str, str] | None = None,
    ) -> None:
        load_dotenv(override=True)
        resolved_key = (api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
        if not resolved_key or resolved_key == "your_gemini_api_key_here":
            raise ConfigurationError("GEMINI_API_KEY is missing or still placeholder in .env.")
        self._client = genai.Client(vertexai=False, api_key=resolved_key)
        self._budget = BudgetTracker(max_budget_usd=max_budget_usd)
        self._max_retries = max_retries
        self._model_lock = threading.Lock()
        self._quota_fallbacks: dict[str, str] = dict(
            GEMINI_MODEL_QUOTA_FALLBACKS if quota_fallbacks is None else quota_fallbacks
        )
        self._downgraded_models: dict[str, str] = {}

    @property
    def budget(self) -> BudgetTracker:
        """Access the active BudgetTracker instance."""
        return self._budget

    def resolve_model(self, model: str) -> str:
        """Return the effective model ID after applying any sticky quota downgrades."""
        with self._model_lock:
            resolved = model
            visited: set[str] = set()
            while resolved in self._downgraded_models and resolved not in visited:
                visited.add(resolved)
                resolved = self._downgraded_models[resolved]
            return resolved

    def _downgrade_on_quota(self, failed_model: str, status: object) -> str | None:
        """Atomically downgrade a quota-exhausted model to its configured fallback if available."""
        with self._model_lock:
            if failed_model in self._downgraded_models:
                return self._downgraded_models[failed_model]
            fallback = self._quota_fallbacks.get(failed_model)
            if not fallback or fallback == failed_model:
                return None
            self._downgraded_models[failed_model] = fallback
            LOGGER.warning(
                "Gemini quota exceeded; downgrading model immediately | from=%s | to=%s | code=%s",
                failed_model,
                fallback,
                status,
            )
            return fallback

    def _call_with_retry(
        self,
        model: str,
        user_prompt: str,
        config: types.GenerateContentConfig,
    ) -> object:
        """Invoke generate_content with immediate quota downgrade and transient backoff."""
        self._budget.check_budget()
        active_model = self.resolve_model(model)
        last_exc: Exception | None = None
        attempt = 0
        while attempt < self._max_retries:
            try:
                resp = self._client.models.generate_content(
                    model=active_model,
                    contents=user_prompt,
                    config=config,
                )
                in_tok, out_tok, think_tok = _extract_usage(resp)
                self._budget.record(active_model, in_tok, out_tok, think_tok)
                return resp
            except (genai_errors.APIError, OSError, TimeoutError) as exc:
                last_exc = exc
                status = getattr(exc, "code", None)
                if _is_quota_exceeded_error(exc):
                    fallback = self._downgrade_on_quota(active_model, status)
                    if fallback is not None:
                        active_model = fallback
                        continue
                attempt += 1
                retryable = status in (429, 500, 502, 503, 504, None)
                if not retryable or attempt >= self._max_retries:
                    break
                sleep_sec = min(24.0, 1.5 * (2 ** (attempt - 1))) + random.uniform(0.1, 0.8)
                LOGGER.warning(
                    "Gemini transient error | model=%s | code=%s | attempt=%d/%d | retry=%.1fs",
                    active_model,
                    status,
                    attempt,
                    self._max_retries,
                    sleep_sec,
                )
                time.sleep(sleep_sec)
        raise LLMAPIError(f"Gemini API call failed for model '{active_model}'.") from last_exc

    def generate_text(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_output_tokens: int = 512,
        thinking_budget: int | None = 0,
        seed: int | None = None,
    ) -> str:
        """Generate plain text output with token accounting and budget enforcement."""
        effective_model = self.resolve_model(model)
        cfg = _build_gen_config(
            model=effective_model,
            system_prompt=system_prompt,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            thinking_budget=thinking_budget,
            seed=seed,
        )
        resp = self._call_with_retry(effective_model, user_prompt, cfg)
        text = getattr(resp, "text", None)
        return str(text).strip() if text else ""

    def generate_json(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        response_schema: type[TModel],
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
        thinking_budget: int | None = 0,
    ) -> TModel:
        """Generate structured JSON validated directly into a Pydantic v2 model."""
        effective_model = self.resolve_model(model)
        cfg = _build_gen_config(
            model=effective_model,
            system_prompt=system_prompt,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            thinking_budget=thinking_budget,
            response_schema=response_schema,
        )
        resp = self._call_with_retry(effective_model, user_prompt, cfg)
        raw_text = str(getattr(resp, "text", "") or "").strip()
        if not raw_text:
            raise LLMAPIError(f"Empty JSON response from model '{self.resolve_model(model)}'.")
        try:
            return response_schema.model_validate_json(raw_text)
        except ValueError as exc:
            raise LLMAPIError(
                f"Invalid JSON payload from model '{self.resolve_model(model)}'."
            ) from exc
