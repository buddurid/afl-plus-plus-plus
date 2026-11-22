"""Offline tests for the Agent SDK path.

Nothing here contacts a provider or spawns the Claude Code CLI. What is worth
testing without a network is exactly what used to break silently:

  * the provider resolver builds the right environment, and REFUSES rather
    than half-configuring when a credential or model is missing;
  * a spec the agent sends is encoded with the configured framing (this is
    the layer that replaced "ask the model for base64");
  * the deadline hook denies a late tool call but never blocks finalize —
    the bug that cost the last campaign both of its cycles.

Run: python -m agent.tests.sdk_test
"""

from __future__ import annotations

import asyncio
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from agent import config as C


def _reload_config():
    """Re-import the settings module so env changes take effect."""
    import importlib

    import agent.config.settings as settings
    importlib.reload(settings)
    return settings.Config()


def test_provider_env() -> None:
    from agent.llm import provider

    saved = {k: os.environ.get(k) for k in
             ("FUZZ_SDK_BASE_URL", "FUZZ_SDK_API_KEY", "FUZZ_SDK_MODEL",
              "FUZZ_SDK_PROVIDER_MODE", "OPENAI_BASE_URL", "OPENAI_API_KEY",
              "FUZZ_LLM_MODEL", "FUZZ_SDK_SMALL_MODEL")}
    try:
        os.environ.update({
            "FUZZ_SDK_BASE_URL": "",
            "FUZZ_SDK_API_KEY": "test-key-value-1234",
            "FUZZ_SDK_MODEL": "some-model",
            "FUZZ_SDK_PROVIDER_MODE": "native",
            "OPENAI_BASE_URL": "https://example.invalid/v1",
        })
        cfg = _reload_config()
        provider.CONFIG = cfg

        # <host>/v1 -> <host>/anthropic, so an existing OpenAI .env keeps
        # working when SDK mode is switched on.
        assert provider.resolve_base_url() == "https://example.invalid/anthropic", \
            provider.resolve_base_url()

        env = provider.provider_env()
        assert env["ANTHROPIC_BASE_URL"] == "https://example.invalid/anthropic"
        assert env["ANTHROPIC_MODEL"] == "some-model"
        # Both auth vars must be set: the CLI prefers AUTH_TOKEN, some
        # gateways want x-api-key, and leaving either inherited would point a
        # third-party base URL at an unrelated credential.
        assert env["ANTHROPIC_AUTH_TOKEN"] == "test-key-value-1234"
        assert env["ANTHROPIC_API_KEY"] == "test-key-value-1234"
        assert env["DISABLE_AUTOUPDATER"] == "1"
        print("  provider env OK:", sorted(env))

        # The fingerprint must never contain the whole credential.
        desc = provider.describe_provider()
        assert "test-key-value-1234" not in desc, desc
        print("  describe_provider redacts the key:", desc)

        # Missing credential must raise, not produce a half-configured env.
        os.environ["FUZZ_SDK_API_KEY"] = ""
        os.environ["OPENAI_API_KEY"] = ""
        provider.CONFIG = _reload_config()
        try:
            provider.provider_env()
        except provider.ProviderError as e:
            print("  missing key refused:", str(e)[:60])
        else:
            raise AssertionError("provider_env accepted an empty credential")

        # proxy mode without a gateway URL must refuse too.
        os.environ.update({"FUZZ_SDK_API_KEY": "k" * 20,
                           "FUZZ_SDK_PROVIDER_MODE": "proxy",
                           "FUZZ_SDK_BASE_URL": "",
                           "OPENAI_BASE_URL": ""})
        provider.CONFIG = _reload_config()
        try:
            provider.provider_env()
        except provider.ProviderError as e:
            assert "proxy" in str(e).lower() or "gateway" in str(e).lower()
            print("  proxy without base_url refused")
        else:
            raise AssertionError("proxy mode accepted an empty base URL")
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_spec_encoding() -> None:
    """A spec the agent sends must come out with the configured framing."""
    saved = {k: os.environ.get(k) for k in
             ("FUZZ_INPUT_ENCODER", "FUZZ_HARNESS_HEADER_FIELDS",
              "FUZZ_HARNESS_HEADER_ENDIAN")}
    try:
        os.environ.update({
            "FUZZ_INPUT_ENCODER": "header_strings",
            "FUZZ_HARNESS_HEADER_FIELDS": "0:4 4:4 8:4",
            "FUZZ_HARNESS_HEADER_ENDIAN": "big",
        })
        cfg = _reload_config()

        import agent.strategy.encoders as enc
        import agent.loop.sdk_tools as st
        enc.CONFIG = cfg
        st.CONFIG = cfg

        cands, problems = st._encode_specs([
            {"header": [4, 0, 0], "strings": ["doc.xml", "<r/>"],
             "reasoning": "enable DTD validation"},
            {"text": "plain"},
            {"nothing": "useful"},
        ])
        assert len(cands) == 2, (len(cands), problems)
        data = cands[0].data
        # Big-endian, as the harness decodes it — a little-endian header here
        # is the bug that made control_sweep set the wrong option.
        assert data[:4] == b"\x00\x00\x00\x04", data[:12].hex()
        assert data[4:12] == b"\x00" * 8, data[:12].hex()
        # Strings are delimited by backslash-newline.
        assert b"doc.xml\\\n" in data, data
        assert b"<r/>\\\n" in data, data
        assert cands[0].reasoning == "enable DTD validation"
        # The unusable spec must be reported, not silently dropped.
        assert any("spec[2]" in p for p in problems), problems
        print("  spec encoding OK:", data[:24].hex(), "| problems:", problems)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        _reload_config()


def test_deadline_hook() -> None:
    """The hook must deny a late call and always let finalize through."""
    from agent.loop.sdk_cycle import _make_deadline_hook

    logged: list[str] = []

    # Deadline already passed.
    hook = _make_deadline_hook(time.monotonic() - 1, logged.append)
    denied = asyncio.run(hook({"tool_name": "mcp__fuzz__hunt"}, None, None))
    decision = denied.get("hookSpecificOutput", {}).get("permissionDecision")
    assert decision == "deny", denied
    assert logged, "a denial must be logged"

    allowed = asyncio.run(hook({"tool_name": "mcp__fuzz__finalize_cycle"}, None, None))
    assert allowed == {}, allowed

    # Deadline in the future: everything allowed.
    hook2 = _make_deadline_hook(time.monotonic() + 60, logged.append)
    assert asyncio.run(hook2({"tool_name": "mcp__fuzz__hunt"}, None, None)) == {}
    print("  deadline hook OK: denies late work, never blocks finalize")


def test_server_shape() -> None:
    """All seven tools must be registered under the expected MCP names."""
    from agent.loop.sdk_tools import build_fuzz_server
    from agent.loop.memory import Memory

    server, names = build_fuzz_server({"memory": Memory()})
    assert server is not None
    expected = {
        "mcp__fuzz__get_corpus_coverage",
        "mcp__fuzz__map_coverage_to_functionality",
        "mcp__fuzz__generate_inputs",
        "mcp__fuzz__hunt",
        "mcp__fuzz__control_sweep",
        "mcp__fuzz__validate_candidates",
        "mcp__fuzz__finalize_cycle",
    }
    assert set(names) == expected, set(names) ^ expected
    print("  tool server OK:", len(names), "tools")


def test_options_lock_down_tools() -> None:
    """The agent must not be able to write files or run shell commands."""
    from agent.loop.sdk_cycle import build_options
    from agent.loop.memory import Memory

    saved = {k: os.environ.get(k) for k in
             ("FUZZ_SDK_API_KEY", "FUZZ_SDK_MODEL", "FUZZ_SDK_BASE_URL")}
    try:
        os.environ.update({"FUZZ_SDK_API_KEY": "k" * 20,
                           "FUZZ_SDK_MODEL": "m",
                           "FUZZ_SDK_BASE_URL": "https://example.invalid/anthropic"})
        cfg = _reload_config()
        import agent.loop.sdk_cycle as sc
        import agent.llm.provider as provider
        sc.CONFIG = cfg
        provider.CONFIG = cfg

        opts = build_options({"memory": Memory()}, time.monotonic() + 60,
                             lambda m: None)
        for banned in ("Bash", "Write", "Edit"):
            assert banned in opts.disallowed_tools, opts.disallowed_tools
            assert banned not in opts.allowed_tools, opts.allowed_tools
        # Operator settings must not leak into a research run.
        assert opts.setting_sources == [], opts.setting_sources
        assert opts.max_turns == cfg.sdk_max_turns
        assert "PreToolUse" in (opts.hooks or {})
        print("  options OK: no Bash/Write/Edit, settings isolated, hook armed")
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        _reload_config()


def main() -> int:
    print("provider resolution:")
    test_provider_env()
    print("spec encoding:")
    test_spec_encoding()
    print("deadline hook:")
    test_deadline_hook()
    print("tool server:")
    test_server_shape()
    print("agent options:")
    test_options_lock_down_tools()
    print("\nSDK TEST PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
