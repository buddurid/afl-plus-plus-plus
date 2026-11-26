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
        "mcp__fuzz__trace_to_target",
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


def test_innermost_region_rule() -> None:
    """A covered function with a nested uncovered region must report it.

    Every function has an outermost region spanning its whole body with the
    function's entry count. Folding regions by max (or by any outer-region
    reading) therefore marks every line of an executed function as covered
    and reports a flat 100% for all of them -- which is exactly what the
    first version of this did, hiding all the line-level dark code.
    """
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "ossfuzz_coverage",
        os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__)))), "scripts", "ossfuzz_coverage.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # region = [lineStart, colStart, lineEnd, colEnd, count, fileID,
    #           expandedFileID, kind]; kind 0 == code.
    fn = {"regions": [
        [100, 1, 120, 1, 55, 0, 0, 0],   # whole body, executed 55 times
        [105, 5, 108, 5, 0, 0, 0, 0],    # nested branch, never taken
        [115, 5, 115, 9, 0, 0, 0, 0],    # one dark line
    ]}
    total, covered, uncovered = mod.function_line_coverage(fn)
    assert total == 21, total
    assert uncovered == [[105, 108], [115, 115]], uncovered
    assert covered == 21 - 5, covered
    print(f"  innermost-region rule OK: {covered}/{total} covered, dark={uncovered}")

    # Gap/skipped/expansion regions must not contribute lines.
    fn2 = {"regions": [[10, 1, 12, 1, 3, 0, 0, 0],
                       [11, 1, 11, 9, 0, 0, 0, 3],     # gap
                       [11, 1, 11, 9, 0, 0, 7, 0]]}    # expansion
    total2, covered2, uncovered2 = mod.function_line_coverage(fn2)
    assert total2 == 3 and covered2 == 3 and uncovered2 == [], (total2, covered2, uncovered2)
    print("  gap/expansion regions ignored OK")


def test_dark_set_check() -> None:
    """hunt must refuse targets the corpus already covers."""
    from agent.analysis.digest import OssfuzzCoverage, OssfuzzFunction
    from agent.loop.sdk_tools import _dark_lines_of_file

    oc = OssfuzzCoverage(
        functions=[
            OssfuzzFunction(name="parser.c:alreadyRun", count=99, file="p.c",
                            line=10, lines_total=20, lines_covered=15,
                            lines_uncovered=5, uncovered_ranges=[[12, 16]]),
            OssfuzzFunction(name="parser.c:neverRun", count=0, file="p.c",
                            line=50, lines_total=8),
        ],
        zero_cov_functions=["parser.c:neverRun"],
    )
    # A function that ran is not a legitimate hunt target...
    assert not oc.is_dark("alreadyRun"), "covered function accepted as dark"
    # ...one that never ran is, by short name or qualified name.
    assert oc.is_dark("neverRun")
    assert oc.is_dark("parser.c:neverRun")

    dark = _dark_lines_of_file(oc, "p.c")
    # uncovered ranges of the executed function + all lines of the dark one
    assert {12, 13, 14, 15, 16} <= dark, sorted(dark)[:10]
    assert 50 in dark and 57 in dark, sorted(dark)[:20]
    assert 11 not in dark, "a covered line must not count as a target"
    print(f"  dark-set check OK: {len(dark)} dark lines in p.c, covered lines excluded")


def test_brief_matches_the_sdk_toolset() -> None:
    """The shared brief must not promise tools or budgets SDK mode lacks.

    It used to tell a plateaued agent to call `propose_new_attack_surfaces`,
    which does not exist in SDK mode, and to quote FUZZ_AGENT_MAX_STEPS as
    the action budget -- several times smaller than FUZZ_SDK_MAX_TURNS, which
    is what actually bounds an SDK cycle.
    """
    import types

    from agent.loop.brief import build_brief
    from agent.loop.sdk_tools import build_fuzz_server
    from agent.loop.memory import Memory

    _server, tool_names = build_fuzz_server({"memory": Memory()})
    available = {n.rsplit("__", 1)[-1] for n in tool_names}

    snapshot = types.SimpleNamespace(seeds=[], num_edges=0)
    mem = Memory()

    text = build_brief(mem, snapshot, max_steps=40)
    assert "at most 40 actions" in text, text[-300:]

    # Any tool the brief names must be one SDK mode actually exposes.
    for name in ("propose_new_attack_surfaces", "generate_neighbors",
                 "map_coverage_to_functionality", "hunt", "control_sweep"):
        if name in text:
            assert name in available, (
                f"brief names {name!r}, which SDK mode does not provide")
    print(f"  brief OK: budget honoured, no unavailable tool named "
          f"(SDK exposes {len(available)})")


def test_callgraph() -> None:
    """The static call graph: sibling-harness exclusion, paths, frontier."""
    from agent.analysis import callgraph as cg

    # A project usually ships many fuzz targets, each defining the same entry
    # symbol. Parsing them all collapses every entry into one node and invents
    # edges -- the first version reported that libxml2's xml harness calls
    # XPath, which it does not.
    graph = cg.build()
    if graph is None:
        print("  (no FUZZ_SOURCE_DIR configured — skipped)")
        return
    assert graph.entry, graph.entry
    print(f"  parsed {len(graph.edges)} functions; "
          f"skipped {len(graph.skipped_files)} sibling harness(es)")

    reach = graph.reachable()
    assert reach, "nothing reachable from the entry point"

    # A path must start at the entry and be a real chain of call edges.
    target = next((n for n in sorted(reach) if graph.edges.get(n)), None)
    path = graph.path_to(target)
    assert path and path[0] == graph.entry and path[-1] == target, path
    for caller, callee in zip(path, path[1:]):
        assert callee in graph.edges[caller], f"{caller} does not call {callee}"
    print(f"  path to {target}: {len(path)} hops, every edge verified")

    # The frontier is the first covered->uncovered transition on the path.
    covered = {"a", "b"}
    edge = cg.frontier_edge(["a", "b", "c", "d"], covered.__contains__)
    assert edge == ("b", "c"), edge
    # No frontier when the whole path is covered.
    assert cg.frontier_edge(["a", "b"], covered.__contains__) is None
    print("  frontier detection OK: stops at the first covered->dark call")


def test_target_ledger() -> None:
    """A proven target is withheld; a failed one is only down-weighted.

    Nothing used to record a SUCCESS, so the fixed coverage digest offered the
    same winner every cycle and three independent cycles in a row attacked the
    same XHTML serializer. This is the regression test for that.
    """
    import random
    import tempfile

    from agent.loop.memory import Memory
    from agent.loop.sdk_tools import _rank_and_sample

    class F:
        def __init__(self, name, mass):
            self.name = name
            self.mass = mass

    with tempfile.TemporaryDirectory() as tmp:
        mem = Memory(os.path.join(tmp, "mem.json"))
        items = [F(f"fn{i}", 100 - i) for i in range(10)]
        score = lambda f: float(f.mass)  # noqa: E731

        mem.record_target_attempts(["fn0"], unlocked=True, detail="proved")
        mem.record_target_attempts(["fn1"])  # attacked and missed

        assert mem.unlocked_targets() == {"fn0"}
        assert mem.attempt_counts()["fn1"] == 1

        rng = random.Random(7)
        chosen, pool, dropped = _rank_and_sample(items, score, 9, mem, rng)
        names = {f.name for f in chosen}
        assert "fn0" not in names, "an unlocked target was offered again"
        assert dropped == 1
        assert pool == 9, pool
        assert "fn1" in names, "a failed target must stay available, not vanish"
    print("  ledger OK: unlocked target withheld, failed target retained")


def test_selection_is_not_deterministic() -> None:
    """Repeated selections must not always return the same target first.

    The point of sampling: with a strictly ranked list every cycle gets the
    same #1 and the campaign converges on one feature.
    """
    import random

    from agent.loop.sdk_tools import _rank_and_sample

    class F:
        def __init__(self, name, mass):
            self.name = name
            self.mass = mass

    items = [F(f"fn{i}", 100 - i) for i in range(30)]
    score = lambda f: float(f.mass)  # noqa: E731
    firsts = set()
    for seed in range(20):
        chosen, _pool, _dropped = _rank_and_sample(
            items, score, 5, None, random.Random(seed))
        assert len(chosen) == 5
        firsts.add(chosen[0].name)
    assert len(firsts) > 1, "selection collapsed to a single deterministic target"

    # ...and the sampling can be switched off for a reproducible run.
    saved = os.environ.get("FUZZ_TARGET_SAMPLE")
    os.environ["FUZZ_TARGET_SAMPLE"] = "0"
    try:
        cfg = _reload_config()
        import agent.loop.sdk_tools as st
        real, st.CONFIG = st.CONFIG, cfg
        try:
            a, _, _ = _rank_and_sample(items, score, 5, None, random.Random(1))
            b, _, _ = _rank_and_sample(items, score, 5, None, random.Random(2))
            assert [f.name for f in a] == [f.name for f in b] == [
                f"fn{i}" for i in range(5)]
        finally:
            st.CONFIG = real
    finally:
        if saved is None:
            os.environ.pop("FUZZ_TARGET_SAMPLE", None)
        else:
            os.environ["FUZZ_TARGET_SAMPLE"] = saved
        _reload_config()
    print("  selection OK: varies by default, strictly ranked when disabled")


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
    print("line-level coverage:")
    test_innermost_region_rule()
    print("dark-set check:")
    test_dark_set_check()
    print("brief/toolset agreement:")
    test_brief_matches_the_sdk_toolset()
    print("call graph:")
    test_callgraph()
    print("target ledger:")
    test_target_ledger()
    print("target selection:")
    test_selection_is_not_deterministic()
    print("\nSDK TEST PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
