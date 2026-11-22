"""The chat client: one provider, several models, many ways to fail.

The agent runs against OpenAI-compatible endpoints whose reliability varies
minute to minute. Two independent retry axes handle that:

  * ACROSS MODELS (`chat`) — availability is model-specific; one model returns
    an empty body or a 4xx while another answers normally.
  * ACROSS TIME (`chat_json`) — failures arrive in clustered waves that hit
    every fallback model at once, so model fan-out alone is not enough.

The empty-body failure is worth naming because it is not an error: reasoning
endpoints spend their whole hidden reasoning budget on a hard prompt and stop
with finish_reason=stop and no content. It looks like success and must be
retried like a failure.
"""

from __future__ import annotations

import time
from typing import Any, Optional

from ..config import CONFIG
from .errors import LLMError
from .json_parse import extract_json

# Provider status codes worth retrying: gateway/origin failures and throttling.
RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 522, 524}


def _now() -> float:
    return time.monotonic()


class LLM:
    """Minimal wrapper over the `openai` client with a model fallback chain."""

    def __init__(self) -> None:
        if not CONFIG.openai_api_key:
            raise LLMError(
                "OPENAI_API_KEY is not set. Export it before running the agent.")
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as e:  # pragma: no cover
            raise LLMError("The 'openai' package is required: pip install openai") from e

        self._client = OpenAI(
            api_key=CONFIG.openai_api_key,
            base_url=CONFIG.openai_base_url or None,
            timeout=CONFIG.llm_timeout,
            max_retries=0,          # retries are handled explicitly below
        )
        self.model = CONFIG.openai_model
        self.models = _model_chain()

    # --- single completion -------------------------------------------------

    def chat(self, system: str, user: str, json_mode: bool = False,
             temperature: Optional[float] = None, max_tokens: int = 4096,
             deadline: Optional[float] = None) -> str:
        """Return the response text, trying each model in the chain.

        Raises the last error when every model fails or the deadline passes.
        """
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        last: Exception | None = None

        for model in self.models:
            if deadline is not None and _now() > deadline:
                break
            kwargs: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": (CONFIG.llm_temperature if temperature is None
                                else temperature),
                "max_tokens": max_tokens,
            }
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            try:
                resp = self._create_with_retry(kwargs, attempts=1)
            except Exception as e:  # noqa: BLE001 - provider errors are opaque
                last = e
                continue
            content = resp.choices[0].message.content or ""
            if content.strip():
                return content
            last = LLMError("LLM returned empty response")

        raise last or LLMError("LLM returned empty response")

    def raw_chat(self, messages: list[dict], tools: Optional[list] = None,
                 temperature: Optional[float] = None) -> Any:
        """Full-control call for the agentic loop: returns the raw response so
        the caller can inspect tool_calls. Tries each fallback model."""
        last: Exception | None = None
        for model in self.models:
            kwargs: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": (CONFIG.llm_temperature if temperature is None
                                else temperature),
            }
            if tools:
                kwargs["tools"] = tools
            try:
                resp = self._create_with_retry(kwargs, attempts=2)
            except Exception as e:  # noqa: BLE001
                last = e
                continue
            if resp.choices and resp.choices[0].message.content:
                return resp
            if resp.choices and getattr(resp.choices[0].message, "tool_calls", None):
                return resp
            last = LLMError("LLM returned empty response")
        raise last or LLMError("LLM returned empty response")

    def _create_with_retry(self, kwargs: dict[str, Any], attempts: int = 3) -> Any:
        """Create a completion, retrying transient provider failures.

        A status we cannot read (connection reset, no response object) is
        treated as retryable — those are the gateway failures, not bad requests.
        """
        last: Exception | None = None
        for i in range(max(1, attempts)):
            try:
                return self._client.chat.completions.create(**kwargs)
            except Exception as e:  # noqa: BLE001 - provider errors are opaque
                status = getattr(getattr(e, "response", None), "status_code", None)
                retryable = status in RETRYABLE_STATUS or status is None
                if not retryable or i == attempts - 1:
                    raise
                last = e
                time.sleep(CONFIG.llm_retry_backoff * (i + 1))
        raise last  # pragma: no cover - loop always returns or raises

    # --- JSON completion ---------------------------------------------------

    def chat_json(self, system: str, user: str, attempts: int = 4,
                  deadline: Optional[float] = None, **kw: Any) -> Any:
        """Chat and parse JSON, retrying across time as well as across models.

        Alternates json_mode and nudges temperature on later rounds to escape
        a bad provider window. `deadline` (monotonic seconds) bounds the total
        wall time across all retries.
        """
        last: Exception | None = None

        for i in range(max(1, attempts)):
            if deadline is not None and _now() > deadline:
                break
            round_kw = dict(kw)
            if i > 0 and "temperature" not in round_kw:
                round_kw["temperature"] = 0.8 if i % 2 else 0.4
            try:
                raw = self.chat(system, user, json_mode=(i % 2 == 0),
                                deadline=deadline, **round_kw)
                return extract_json(raw)
            except Exception as e:  # noqa: BLE001
                # Covers provider 5xx, empty bodies (LLMError) and malformed
                # JSON — all of which come in time-clustered waves.
                last = e
                if deadline is not None and _now() > deadline:
                    break
                if i < attempts - 1:
                    time.sleep(CONFIG.llm_retry_backoff * (i + 1))

        if isinstance(last, LLMError):
            raise last
        raise LLMError(f"chat_json failed after {attempts} attempts: {last}")


def _model_chain() -> list[str]:
    """The primary model followed by configured fallbacks, deduplicated."""
    chain = [CONFIG.openai_model]
    for name in CONFIG.llm_fallback_models.split(","):
        name = name.strip()
        if name and name != CONFIG.openai_model:
            chain.append(name)
    return chain


def get_llm() -> LLM:
    return LLM()
