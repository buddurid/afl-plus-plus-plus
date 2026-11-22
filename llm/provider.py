"""Which provider the agent harness talks to, and how.

The Claude Agent SDK drives the Claude Code CLI, and that CLI speaks the
ANTHROPIC MESSAGES API. It is not tied to Anthropic as a vendor: any endpoint
that implements that wire format works, selected entirely through environment
variables. This module is the single place that turns our configuration into
those variables.

Two tiers, because providers come in two shapes:

  native   The provider exposes an Anthropic-compatible endpoint. Point
           FUZZ_SDK_BASE_URL at it and you are done. Moonshot/Kimi serves one
           at https://api.moonshot.ai/anthropic alongside its OpenAI endpoint,
           and Anthropic itself is just the default case of this tier.

  proxy    The provider only speaks the OpenAI format. Run a translating
           gateway (LiteLLM: `litellm --config ... --port 4000`) and point
           FUZZ_SDK_BASE_URL at the gateway. Nothing here changes; the tier
           exists so a misconfiguration fails with a message that says what to
           do instead of a confusing 404 from the CLI.

Keeping this separate from `client.py` matters: that module owns the legacy
OpenAI path, which the non-SDK execution modes still use. A campaign can run
either, against the same key, without the two fighting over env vars.
"""

from __future__ import annotations

import os

from ..config import CONFIG


class ProviderError(RuntimeError):
    """Configuration that cannot produce a working provider."""


def _strip_openai_suffix(url: str) -> str:
    """`https://host/v1` -> `https://host`. Tolerates a trailing slash."""
    trimmed = url.rstrip("/")
    return trimmed[: -len("/v1")] if trimmed.endswith("/v1") else trimmed


def resolve_base_url() -> str:
    """The Anthropic-format endpoint to call.

    Explicit configuration wins. Failing that we try to derive one from the
    OpenAI base URL already configured for the legacy client, because a
    provider that serves `<host>/v1` very often serves `<host>/anthropic` too
    — that is exactly the shape Moonshot uses. Deriving it means an existing
    .env keeps working when the SDK mode is switched on; it is a convenience,
    never a guess that can silently pick the wrong vendor, since the host is
    taken verbatim from what the user already configured.
    """
    explicit = CONFIG.sdk_base_url.strip()
    if explicit:
        return explicit.rstrip("/")

    openai_url = (CONFIG.openai_base_url or "").strip()
    if not openai_url or "api.openai.com" in openai_url:
        # Anthropic's own endpoint is the CLI's default; returning "" lets the
        # CLI use it rather than us hardcoding the hostname.
        return ""
    return _strip_openai_suffix(openai_url) + "/anthropic"


def resolve_api_key() -> str:
    """The credential, preferring an SDK-specific one over the shared key."""
    return (CONFIG.sdk_api_key or CONFIG.openai_api_key or "").strip()


def resolve_model() -> str:
    """The model id the harness should run on."""
    return (CONFIG.sdk_model or CONFIG.openai_model or "").strip()


def provider_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Environment for the Claude Code subprocess.

    Returned as a dict for `ClaudeAgentOptions(env=...)` rather than exported
    into our own process: the credential then exists only in the child's
    environment, one campaign can run two providers, and an ANTHROPIC_API_KEY
    the user happens to have exported for something else cannot leak into a
    run that is supposed to be talking to a different vendor.
    """
    key = resolve_api_key()
    if not key:
        raise ProviderError(
            "no API key: set FUZZ_SDK_API_KEY or OPENAI_API_KEY in agent/.env")

    model = resolve_model()
    if not model:
        raise ProviderError(
            "no model: set FUZZ_SDK_MODEL (or FUZZ_LLM_MODEL) in agent/.env")

    base_url = resolve_base_url()
    mode = (CONFIG.sdk_provider_mode or "native").strip().lower()
    if mode == "proxy" and not base_url:
        raise ProviderError(
            "FUZZ_SDK_PROVIDER_MODE=proxy needs FUZZ_SDK_BASE_URL pointing at "
            "an OpenAI->Anthropic gateway (e.g. http://localhost:4000 from "
            "`litellm --config litellm.yaml --port 4000`)")

    env: dict[str, str] = {
        # Both are set to the same value on purpose. The CLI prefers
        # AUTH_TOKEN (sent as `Authorization: Bearer`) but some gateways
        # authenticate on `x-api-key` instead, and leaving the other one
        # inherited from the parent shell would point a third-party base URL
        # at an unrelated Anthropic credential.
        "ANTHROPIC_AUTH_TOKEN": key,
        "ANTHROPIC_API_KEY": key,
        "ANTHROPIC_MODEL": model,
        # Reproducibility: a research tool should not change behaviour because
        # a background update landed mid-campaign, and campaign telemetry is
        # nobody's business but ours.
        "DISABLE_AUTOUPDATER": "1",
        "DISABLE_TELEMETRY": "1",
        "DISABLE_ERROR_REPORTING": "1",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    }
    if base_url:
        env["ANTHROPIC_BASE_URL"] = base_url
    if CONFIG.sdk_small_model.strip():
        # Subagents and the CLI's own cheap calls (titles, summaries) run here.
        env["ANTHROPIC_SMALL_FAST_MODEL"] = CONFIG.sdk_small_model.strip()
        env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] = CONFIG.sdk_small_model.strip()
    if CONFIG.sdk_max_output_tokens > 0:
        env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(CONFIG.sdk_max_output_tokens)

    env.update(extra or {})
    return env


def describe_provider() -> str:
    """One line for the cycle log. Never includes the credential."""
    base = resolve_base_url() or "(anthropic default)"
    key = resolve_api_key()
    fingerprint = f"{key[:6]}...{key[-4:]}" if len(key) > 12 else "(set)"
    return (f"provider={CONFIG.sdk_provider_mode} url={base} "
            f"model={resolve_model()} key={fingerprint}")


def cli_available() -> bool:
    """Whether the Claude Code CLI the SDK drives is installed.

    The SDK is a Python wrapper around a Node binary. A missing binary is a
    deployment problem, not a provider problem, and it is worth separating the
    two in the error message.
    """
    from shutil import which

    if CONFIG.sdk_cli_path.strip():
        return os.path.isfile(CONFIG.sdk_cli_path.strip())
    return which("claude") is not None
