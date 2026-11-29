"""The fuzzing toolset, exposed to the Claude Agent SDK as an MCP server.

Same tools, same names, same deterministic implementations as `tools.py` —
what changes is WHO AUTHORS THE INPUT.

In the LangGraph/ReAct paths, `generate_inputs` and `hunt` each made their own
nested LLM call: the tool was handed a target and went off to ask a model for
candidates. That is why the generator had to be fed source excerpts on every
call, and why a failed attempt taught the agent nothing — the reasoning
happened inside the tool, out of the transcript.

Here the agent reads the target's source itself (Read/Grep/Glob, scoped to
FUZZ_SOURCE_DIR) and passes the input it wants as a SPEC. The tool encodes it
through `strategy.encoders`, runs it, and reports what happened. No nested LLM
call exists anywhere in this module, so a failure comes back into the agent's
own context where it can inform the next attempt.

`map_coverage_to_functionality` deliberately returns NO source text: just file
paths, percentages and unreached function names. The agent opens what it
decides it needs. That is the whole point of giving it a filesystem.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import time
from typing import Any

from claude_agent_sdk import create_sdk_mcp_server, tool

from ..analysis import callgraph as cg
from ..analysis.subsystems import dark_feature_targets, short_name
from ..config import CONFIG
from ..core import analyze, replay as cover_replay, validate_candidates
from ..strategy.encoders import encode_candidate, schema_hint
from ..strategy.types import Candidate
from ..utils.scratch import make_scratch_dir
from .tools import (_tool_control_sweep, _tool_finalize_cycle,
                    _tool_get_coverage, _tool_validate, already_accepted)

SERVER_NAME = "fuzz"


def _ok(payload: Any) -> dict[str, Any]:
    """An MCP tool result carrying a JSON document."""
    return {"content": [{"type": "text",
                         "text": json.dumps(payload, default=str)[:12000]}]}


# --------------------------------------------------------------------------- #
# Candidate specs
# --------------------------------------------------------------------------- #

# What the agent sends instead of raw bytes. The framing (field widths, byte
SPEC_SCHEMA = {
    "type": "object",
    "properties": {
        "specs": {
            "type": "array",
            "description": "Inputs to build, as bytes you have worked out "
                           "from the harness source.",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string",
                             "description": "The whole input, as text."},
                    "hex": {"type": "string",
                            "description": "The whole input, as lowercase "
                                           "hex with no separators."},
                    "parts": {
                        "type": "array",
                        "description": "For a harness that reads a fixed "
                                       "header before the payload: the "
                                       "segments in order. Each is "
                                       "{\"text\": ...}, {\"hex\": ...}, or "
                                       "one integer field written as "
                                       "{\"u32be\": N} (also u8, u16be, "
                                       "u16le, u32le, u64be, u64le).",
                        "items": {"type": "object"},
                    },
                    "reasoning": {"type": "string",
                                  "description": "Which gated feature this is "
                                                 "meant to reach, and why."},
                },
            },
        },
    },
    "required": ["specs"],
}

HUNT_SCHEMA = {
    "type": "object",
    "properties": {
        "target_file": {
            "type": "string",
            "description": "Source file whose dark functions these inputs "
                           "are meant to reach, as reported by "
                           "map_coverage_to_functionality.",
        },
        "functions": {
            "type": "array",
            "items": {"type": "string"},
            "description": "NEVER-EXECUTED functions being targeted. A "
                           "function the corpus already runs is rejected: "
                           "reaching it would prove nothing.",
        },
        "target_lines": {
            "type": "object",
            "description": "Specific uncovered LINES to reach inside a "
                           "function that already executes. This is how you "
                           "target a big partially-covered routine.",
            "properties": {
                "file": {"type": "string",
                         "description": "File as the digest names it, "
                                        "e.g. libxml2/parser.c"},
                "lines": {"type": "array", "items": {"type": "integer"},
                          "description": "Currently-uncovered line numbers."},
            },
        },
        "specs": SPEC_SCHEMA["properties"]["specs"],
    },
    "required": ["specs"],
}


def _encode_specs(specs: Any) -> tuple[list[Candidate], list[str]]:
    """Specs -> candidates, plus a note per spec that produced nothing."""
    candidates: list[Candidate] = []
    problems: list[str] = []
    if not isinstance(specs, list):
        return candidates, ["`specs` must be an array of objects"]

    for i, spec in enumerate(specs):
        if not isinstance(spec, dict):
            problems.append(f"spec[{i}]: not an object")
            continue
        try:
            data = encode_candidate(spec, CONFIG.gen_candidate_bytes)
        except Exception as e:  # noqa: BLE001 - a bad spec is the agent's problem to fix
            problems.append(f"spec[{i}]: {type(e).__name__}: {e}")
            continue
        if not data:
            problems.append(
                f"spec[{i}]: produced no bytes — supply `text`, `hex` or `parts`")
            continue
        candidates.append(Candidate(data=data,
                                    reasoning=str(spec.get("reasoning", ""))[:400]))
    return candidates, problems


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #


def _covered_names(oc) -> set[str]:
    """Short names of every function the corpus executed."""
    out: set[str] = set()
    for fn in oc.functions:
        if fn.count > 0:
            out.add(fn.name.rsplit(":", 1)[-1])
    return out


def _graph(ctx: dict):
    """The static call graph, built once per cycle (~1s) and cached in ctx."""
    if "callgraph" not in ctx:
        try:
            ctx["callgraph"] = cg.build()
        except Exception:  # noqa: BLE001 - the graph is an aid, never a gate
            ctx["callgraph"] = None
    return ctx["callgraph"]


def _dark_lines_of_file(oc, path: str) -> set[int]:
    """Line numbers in `path` that the corpus never executed.

    Built from the per-function uncovered ranges in the digest, plus every
    line of a function in that file which never ran at all.
    """
    dark: set[int] = set()
    for fn in oc.functions:
        if fn.file != path:
            continue
        if fn.count == 0 and fn.lines_total:
            dark.update(range(fn.line, fn.line + fn.lines_total))
        for start, end in (fn.uncovered_ranges or []):
            dark.update(range(int(start), int(end) + 1))
    return dark


def _rng(ctx: dict) -> random.Random:
    """One RNG per cycle. Seeded fresh unless FUZZ_TARGET_SEED pins it."""
    if "_rng" not in ctx:
        seed = CONFIG.target_seed or None
        ctx["_rng"] = random.Random(seed)
    return ctx["_rng"]


def _rank_and_sample(items, score_of, limit: int, mem, rng,
                     attempt_penalty: float = 2.0) -> tuple[list, int, int]:
    """Choose `limit` targets from a scored pool. -> (chosen, pool, dropped).

    A strict ranking is deterministic, and the digest it ranks does not change
    during a campaign: every cycle is then handed the same #1 target and
    re-attacks code an earlier cycle already unlocked. Weighted sampling from
    the top of the ranking keeps a strong target likely without making it
    certain, so successive cycles spread out over the dark surface.

    Targets the ledger records as UNLOCKED are dropped outright; targets that
    were attacked and resisted are down-weighted, not removed — a failed
    precondition says the attempt was wrong, not that the target is.
    """
    attempts = mem.attempt_counts() if mem is not None else {}
    unlocked = mem.unlocked_targets() if mem is not None else set()

    scored: list[tuple[float, Any]] = []
    dropped = 0
    for item in items:
        name = short_name(item.name)
        if name in unlocked:
            dropped += 1
            continue
        score = float(score_of(item))
        if score <= 0:
            continue
        score /= 1.0 + attempt_penalty * attempts.get(name, 0)
        scored.append((score, item))
    scored.sort(key=lambda t: -t[0])

    if not CONFIG.target_sample or len(scored) <= limit:
        return [it for _s, it in scored[:limit]], len(scored), dropped

    pool_size = max(limit, limit * max(1, CONFIG.target_pool_factor))
    weights = [s for s, _it in scored[:pool_size]]
    entries = [it for _s, it in scored[:pool_size]]
    chosen: list[Any] = []
    while entries and len(chosen) < limit:
        total = sum(weights)
        if total <= 0:
            break
        r = rng.random() * total
        acc, idx = 0.0, len(weights) - 1
        for i, w in enumerate(weights):
            acc += w
            if acc >= r:
                idx = i
                break
        chosen.append(entries.pop(idx))
        weights.pop(idx)
    return chosen, len(scored), dropped


def _functions_owning(oc, path: str, lines: set[int]) -> set[str]:
    """Short names of the functions in `path` that contain any of `lines`."""
    out: set[str] = set()
    if oc is None or not path:
        return out
    for fn in oc.functions:
        if fn.file != path or not fn.lines_total:
            continue
        lo, hi = fn.line, fn.line + fn.lines_total
        if any(lo <= n < hi for n in lines):
            out.add(short_name(fn.name))
    return out


def _record_targets(ctx: dict, wanted: set[str], reached: list[str],
                    want_file: str, want_lines: set[int],
                    reached_lines: list[int]) -> None:
    """Write the cycle's aim and its outcome into the target ledger.

    Both halves matter. Recording the hit stops the next cycle being offered
    code we already proved we can reach; recording the miss lets a target that
    has resisted several attempts fall down the ranking without vanishing.
    """
    mem = ctx.get("memory")
    if mem is None:
        return
    try:
        hit = set(reached)
        if hit:
            mem.record_target_attempts(sorted(hit), unlocked=True,
                                       detail="reached by a hunt input")
        missed = sorted(wanted - hit)
        if missed:
            mem.record_target_attempts(missed)
        if want_lines:
            if reached_lines:
                mem.record_target_attempts(
                    [f"{want_file}#{n}" for n in reached_lines],
                    unlocked=True, detail="line reached by a hunt input")
            owners = _functions_owning(ctx.get("coverage"), want_file, want_lines)
            if owners:
                mem.record_target_attempts(sorted(owners))
    except Exception:  # noqa: BLE001 - memory is a nicety, never a gate
        pass


def build_fuzz_server(ctx: dict):
    """An MCP server bound to one cycle's context.

    `ctx` is the same dict the other execution paths use, so the SIGTERM
    forced-finalize handler and the driver's report reader see identical
    state regardless of which mode produced it.
    """

    @tool("get_corpus_coverage",
          "Edge and function coverage of the current corpus. Call this first.",
          {"type": "object", "properties": {}})
    async def get_corpus_coverage(args: dict[str, Any]) -> dict[str, Any]:
        return _ok(_tool_get_coverage(None, ctx))

    @tool("map_coverage_to_functionality",
          "Where the unexecuted code is, at LINE level. Returns never-executed "
          "functions AND partially-covered functions with the exact line "
          "ranges inside them that never run. Returns no source text — open "
          "the lines you care about with Read/Grep yourself.",
          {"type": "object",
           "properties": {"limit": {"type": "integer",
                                    "description": "How many of each kind "
                                                   "to return (default 20)."}}})
    async def map_coverage_to_functionality(args: dict[str, Any]) -> dict[str, Any]:
        snap = ctx.get("snapshot")
        if snap is None:
            snap = analyze()
            ctx["snapshot"] = snap
        oc = getattr(snap, "ossfuzz_coverage", None)
        if oc is None:
            return _ok({"error": "no llvm-cov digest — set FUZZ_OSSFUZZ_REPORT_DIR"})

        limit = int(args.get("limit") or 20)
        by_name = {f.name: f for f in oc.functions}
        ctx["coverage"] = oc

        # Static reachability from the harness entry. Grouping by file called
        # 1267 libxml2 functions "dark but reachable"; following the call graph
        # from the entry point gives ~100. The rest sit in subsystems this
        # harness never calls, so offering them wastes the whole cycle.
        graph = _graph(ctx)
        depths = graph.depths() if graph else {}

        mem = ctx.get("memory")
        rng = _rng(ctx)
        attempts = mem.attempt_counts() if mem is not None else {}

        def describe(fn) -> dict:
            out = {
                "function": fn.name,
                "file": fn.file,
                "line": fn.line,
                "source_path": (os.path.join(CONFIG.source_dir, fn.file)
                                if CONFIG.source_dir else fn.file),
                "lines_total": fn.lines_total,
                "lines_uncovered": fn.lines_uncovered,
                "pct_covered": fn.pct,
            }
            if fn.uncovered_ranges:
                out["uncovered_lines"] = fn.render_ranges(12)
            short = short_name(fn.name)
            if depths:
                depth = depths.get(short)
                out["reachable_from_harness"] = depth is not None
                if depth is not None:
                    out["call_depth"] = depth
            tried = attempts.get(short)
            if tried:
                out["prior_attempts"] = tried
            return out

        def _depth_of(fn):
            return depths.get(short_name(fn.name)) if depths else None

        def _mass_score(mass: float, fn) -> float:
            """Unexecuted lines, discounted slightly for call depth.

            Depth used to be the primary sort key, which made the ordering a
            function of the (fixed) call graph alone and handed every cycle
            the same winner. It is a tiebreaker now: a shallow target really
            does have fewer conditions in the way, but not so much fewer that
            it should outrank a target with ten times the dark code.
            """
            depth = _depth_of(fn)
            return mass / (1.0 + 0.15 * depth) if depth is not None else mass

        # Never-executed functions in files this harness actually enters.
        dark = [by_name[n] for n in oc.dark_reachable_functions if n in by_name]
        if depths:
            # No call path from the entry means no input to THIS harness can
            # reach it. That is a FILTER and stays; what is gone is using
            # depth to order what survives it.
            dark = [f for f in dark if short_name(f.name) in depths]

        # Executed functions that still hold unexecuted lines. For a 600-line
        # routine the corpus already enters, these ranges ARE the dark code:
        # "the function ran" is true of almost any input and proves nothing.
        partial = [by_name[n] for n in oc.partial_functions if n in by_name]

        dark_sel, dark_pool, dark_done = _rank_and_sample(
            dark, lambda f: _mass_score(float(f.lines_total or 1), f),
            limit, mem, rng)
        # A partially-covered function keeps its remaining dark lines after an
        # attempt, so it is penalised more gently than a function that was
        # either unlocked or not.
        partial_sel, partial_pool, partial_done = _rank_and_sample(
            partial, lambda f: _mass_score(float(f.lines_uncovered or 0), f),
            limit, mem, rng, attempt_penalty=1.0)

        return _ok({
            "harness_file": CONFIG.harness_file,
            "source_dir": CONFIG.source_dir,
            "input_encoding": schema_hint(),
            "totals": oc.totals,
            "out_of_scope": {
                "note": "Files with ZERO covered lines: this fuzz target never "
                        "calls into them, so no input can reach them. They "
                        "need their own harness. Do not target these.",
                "files": [f for f in oc.unreachable_files if f.endswith((".c", ".cc", ".cpp"))][:20],
            },
            "never_executed_functions": [describe(f) for f in dark_sel],
            "partially_covered_functions": [describe(f) for f in partial_sel],
            "selection": {
                "note": ("These are a SAMPLE drawn from the top of the "
                         "ranking, not the ranking itself, and the order is "
                         "not significance. Judge them on what you read in "
                         "the source. Targets an earlier cycle already proved "
                         "it could reach have been removed, and ones that "
                         "resisted an attempt carry `prior_attempts` and were "
                         "ranked lower."),
                "never_executed_pool": dark_pool,
                "partially_covered_pool": partial_pool,
                "already_unlocked_and_withheld": dark_done + partial_done,
                "sampled": bool(CONFIG.target_sample),
            },
            "call_graph": ({
                "entry": graph.entry,
                "functions_reachable_from_entry": len(depths) if depths else 0,
                "limits": cg.KNOWN_LIMITS,
            } if graph else {"error": "unavailable (set FUZZ_SOURCE_DIR)"}),
            "how_to_target": (
                "1. Choose a target from these samples on the merits — the "
                "dark code you think you can actually gate your way into. "
                "2. OPTIONAL: trace_to_target(function) gives the call path "
                "from the harness entry and names the FRONTIER — the one call "
                "where coverage stops. Worth it when you cannot see from the "
                "source how the target is reached; skip it when you can. "
                "3. hunt(functions=[...]) proves you reached a NEVER-EXECUTED "
                "function. hunt(target_lines={file, lines}) proves you reached "
                "specific uncovered LINES of a function that already runs. "
                "Targets are checked against the digest: naming code that is "
                "already covered is rejected, not counted as a win."),
        })

    @tool("generate_inputs",
          "Build inputs from specs and stage them. The encoder applies the "
          "harness framing — supply values, never encoded bytes.",
          SPEC_SCHEMA)
    async def generate_inputs(args: dict[str, Any]) -> dict[str, Any]:
        candidates, problems = _encode_specs(args.get("specs"))
        if not candidates:
            return _ok({"staged": 0, "problems": problems,
                        "hint": schema_hint()})
        ctx.setdefault("candidates", []).extend(candidates)
        ctx["generated_total"] = ctx.get("generated_total", 0) + len(candidates)
        return _ok({
            "staged": len(candidates),
            "problems": problems,
            "sizes": [len(c.data) for c in candidates],
            "preview": [c.data[:60].hex() for c in candidates[:4]],
            "next": "call validate_candidates to test them against the live campaign",
        })

    @tool("hunt",
          "Build inputs from specs, RUN them under llvm-cov, and report "
          "which targeted DARK functions or UNCOVERED LINES actually "
          "executed, then validate the ones that did. Targets are checked "
          "against the digest first: already-covered code is rejected, so a "
          "pass here means you really did reach something new.",
          HUNT_SCHEMA)
    async def hunt(args: dict[str, Any]) -> dict[str, Any]:
        snap = ctx.get("snapshot")
        if snap is None:
            snap = analyze()
            ctx["snapshot"] = snap

        candidates, problems = _encode_specs(args.get("specs"))
        if not candidates:
            return _ok({"error": "no usable specs", "problems": problems,
                        "hint": schema_hint()})

        oc = ctx.get("coverage") or getattr(snap, "ossfuzz_coverage", None)
        if oc is not None:
            ctx["coverage"] = oc
        target_file = str(args.get("target_file") or "")

        # --- validate the targets BEFORE spending a replay ------------------
        # Without this the agent grades its own homework: it names a function
        # the corpus already executes, the replay trivially confirms it ran,
        # and hunt reports "UNLOCKED" for code that was never dark. That is
        # exactly what happened on the first OSS-Fuzz run -- a confident
        # "confirmed xmlParseExternalSubset" against +0 new functions.
        requested = [short_name(n) for n in (args.get("functions") or [])]
        wanted: set[str] = set()
        rejected: list[str] = []
        for name in requested:
            if oc is None or oc.is_dark(name):
                wanted.add(name)
            else:
                rejected.append(name)

        target_lines = args.get("target_lines") or {}
        want_file = str(target_lines.get("file") or "")
        want_lines: set[int] = set()
        line_rejected: list[int] = []
        if want_file and oc is not None:
            dark_lines = _dark_lines_of_file(oc, want_file)
            for raw in (target_lines.get("lines") or []):
                try:
                    line = int(raw)
                except (TypeError, ValueError):
                    continue
                if line in dark_lines:
                    want_lines.add(line)
                else:
                    line_rejected.append(line)

        if not wanted and not want_lines:
            return _ok({
                "error": "no valid target",
                "rejected_functions": rejected,
                "rejected_lines": line_rejected[:20],
                "why": ("Every target you named is ALREADY COVERED by the "
                        "corpus, so reaching it would prove nothing. Call "
                        "map_coverage_to_functionality and pick a function "
                        "from never_executed_functions, or uncovered line "
                        "numbers from partially_covered_functions."),
            })

        ctx["generated_total"] = ctx.get("generated_total", 0) + len(candidates)

        # --- did it actually reach the code? -------------------------------
        reached: list[str] = []
        reached_lines: list[int] = []
        replay_error = ""
        if cover_replay.available():
            tmp = make_scratch_dir("hunt_")
            try:
                paths = []
                for j, c in enumerate(candidates[:CONFIG.hunt_replay_max]):
                    p = os.path.join(tmp, f"c{j:04d}.bin")
                    with open(p, "wb") as fh:
                        fh.write(c.data)
                    paths.append(p)
                covered_fns, covered_lines = cover_replay.run_coverage_detail(paths)
                reached = sorted(wanted & covered_fns)
                if want_lines:
                    reached_lines = sorted(want_lines & covered_lines.get(want_file, set()))
            except cover_replay.CoverageReplayError as e:
                replay_error = str(e)[:200]
            finally:
                shutil.rmtree(tmp, ignore_errors=True)

        # The ledger is written from the REPLAY result, not from the agent's
        # claim: a target counts as unlocked only when llvm-cov saw it run.
        _record_targets(ctx, wanted, reached, want_file, want_lines, reached_lines)

        gate_open = bool(reached or reached_lines) or not cover_replay.available()
        result: dict[str, Any] = {
            "built": len(candidates),
            "problems": problems,
            "targeted_functions": sorted(wanted),
            "reached_functions": reached,
            "targeted_lines": sorted(want_lines),
            "reached_lines": reached_lines,
            "rejected_as_already_covered": rejected + [str(x) for x in line_rejected[:10]],
            "replay_error": replay_error,
        }

        if not gate_open:
            result["accepted"] = 0
            result["verdict"] = ("precondition WRONG — none of the targeted "
                                 "dark functions or lines executed. Re-read "
                                 "the gating condition in the source and try a "
                                 "different precondition.")
            _remember_failure(ctx, target_file, candidates)
            return _ok(result)

        known = set(snap.all_edges)
        before = len(known)
        accepted, verdicts, known = validate_candidates(candidates, known)
        ctx.setdefault("all_known_edges", set()).update(known)
        ctx["accepted_this_cycle"] = ctx.get("accepted_this_cycle", 0) + len(accepted)
        ctx["new_edges_this_cycle"] = (ctx.get("new_edges_this_cycle", 0)
                                       + len(known) - before)

        if accepted:
            _persist_accepted(accepted)
            proof = ", ".join(reached) or (f"{want_file} lines "
                                           f"{reached_lines}" if reached_lines
                                           else "new edges")
            result["verdict"] = f"UNLOCKED — reached {proof} and added coverage"
        else:
            result["verdict"] = ("reached the code but added no edge the live "
                                 "campaign lacks — try a variant that drives "
                                 "deeper, or a different feature")
            _remember_failure(ctx, target_file, candidates)

        result["accepted"] = len(accepted)
        result["new_edges"] = len(known) - before
        result["verdicts"] = [{"accepted": v.accepted, "reason": v.reasoning}
                              for v in verdicts[:10]]
        return _ok(result)

    @tool("control_sweep",
          "Rewrite a fixed header field across real corpus seeds, keeping "
          "their bodies valid. For features gated behind a header flag, "
          "which mutation rarely sets coherently. You state the framing: "
          "read it out of the harness source first.",
          {"type": "object",
           "properties": {
               "header_bytes": {"type": "integer",
                                "description": "bytes the harness reads "
                                               "before the payload"},
               "option_values": {"type": "array", "items": {"type": "integer"},
                                 "description": "control values to write"},
               "offset": {"type": "integer",
                          "description": "byte offset of the field (default 0)"},
               "width": {"type": "integer",
                         "description": "field width in bytes (default 4)"},
               "endian": {"type": "string", "enum": ["big", "little"],
                          "description": "byte order of the field"},
               "seeds": {"type": "integer",
                         "description": "how many top seeds to rewrite"},
           },
           "required": ["header_bytes", "option_values"]})
    async def control_sweep(args: dict[str, Any]) -> dict[str, Any]:
        return _ok(_tool_control_sweep(
            None, ctx,
            header_bytes=args.get("header_bytes"),
            option_values=args.get("option_values"),
            offset=int(args.get("offset") or 0),
            width=int(args.get("width") or 4),
            endian=args.get("endian") or "big",
            seeds=int(args.get("seeds") or 6)))

    @tool("validate_candidates",
          "Replay everything staged against the target. A candidate is "
          "accepted ONLY if it adds an edge the entire live campaign lacks.",
          {"type": "object", "properties": {}})
    async def validate_candidates_tool(args: dict[str, Any]) -> dict[str, Any]:
        result = _tool_validate(None, ctx)
        if isinstance(result, dict) and result.get("accepted"):
            _persist_staged()
        return _ok(result)

    @tool("trace_to_target",
          "Show the CALL PATH from the harness entry point to a function, "
          "with each hop's coverage, and identify the frontier: the exact "
          "call where coverage stops. Use this before writing specs — the "
          "frontier names the one function whose source holds the gate you "
          "need to satisfy.",
          {"type": "object",
           "properties": {"function": {
               "type": "string",
               "description": "Function to trace to, e.g. xmlParseExternalSubset"}},
           "required": ["function"]})
    async def trace_to_target(args: dict[str, Any]) -> dict[str, Any]:
        name = short_name(str(args.get("function") or ""))
        if not name:
            return _ok({"error": "no function given"})

        graph = _graph(ctx)
        if graph is None:
            return _ok({"error": "no call graph — set FUZZ_SOURCE_DIR"})

        snap = ctx.get("snapshot")
        if snap is None:
            snap = analyze()
            ctx["snapshot"] = snap
        oc = ctx.get("coverage") or getattr(snap, "ossfuzz_coverage", None)
        if oc is None:
            return _ok({"error": "no llvm-cov digest — set FUZZ_OSSFUZZ_REPORT_DIR"})
        ctx["coverage"] = oc

        covered = ctx.setdefault("_covered_names", _covered_names(oc))
        is_covered = covered.__contains__

        path = graph.path_to(name)
        if not path:
            return _ok({
                "function": name,
                "reachable": False,
                "callers": graph.callers_of(name),
                "note": ("No direct-call path from the harness entry. Either "
                         "this function belongs to a subsystem this harness "
                         "never calls — in which case no input can reach it "
                         "and you should pick another target — or it is "
                         "reached through a function pointer, which this "
                         "graph cannot follow."),
                "limits": cg.KNOWN_LIMITS,
            })

        frontier = cg.frontier_edge(path, is_covered)
        target_fn = oc.by_name(name) or next(
            (f for f in oc.functions if f.name.rsplit(":", 1)[-1] == name), None)

        result: dict[str, Any] = {
            "function": name,
            "reachable": True,
            "call_depth": len(path) - 1,
            "path": cg.describe_path(path, graph, is_covered),
            "callers": graph.callers_of(name)[:10],
            "limits": cg.KNOWN_LIMITS,
        }
        if target_fn is not None:
            result["target"] = {
                "file": target_fn.file,
                "line": target_fn.line,
                "executed": target_fn.count > 0,
                "pct_covered": target_fn.pct,
                "lines_uncovered": target_fn.lines_uncovered,
                "uncovered_lines": target_fn.render_ranges(12),
                "source_path": (os.path.join(CONFIG.source_dir, target_fn.file)
                                if CONFIG.source_dir else target_fn.file),
            }
        if frontier:
            caller, callee = frontier
            file_, line = graph.where.get(caller, ("?", 0))
            result["frontier"] = {
                "caller": caller,
                "callee": callee,
                "caller_file": file_,
                "caller_line": line,
                "caller_source_path": (os.path.join(CONFIG.source_dir, file_)
                                       if CONFIG.source_dir else file_),
                "what_to_do": (f"{caller} RUNS but {callee} never does. Read "
                               f"{caller} and find the condition guarding its "
                               f"call to {callee} — that condition is your "
                               f"precondition."),
            }
        else:
            result["frontier"] = None
            result["note"] = ("Every hop on this path already executes; the "
                              "target is reached but only partly covered. "
                              "Target its uncovered LINES with "
                              "hunt(target_lines=...) instead.")
        return _ok(result)

    @tool("finalize_cycle",
          "Record results and end the cycle. REQUIRED as the last call.",
          {"type": "object",
           "properties": {"summary": {
               "type": "string",
               "description": "What was learned: which preconditions were "
                              "right, which were wrong, and why."}}})
    async def finalize_cycle(args: dict[str, Any]) -> dict[str, Any]:
        # The agent is told to always end with finalize, so it reaches for it
        # at the end of every stage, not just the last one. Finalizing early
        # would record a cycle in memory and sweep staging while there is
        # still work to do, so until the runner opens the gate we decline and
        # say what to do instead.
        if not ctx.get("allow_finalize"):
            return _ok({"finalized": False,
                        "note": "Not the end of the cycle yet — there is more "
                                "work to do. Continue; you will be asked to "
                                "finalize when it is time."})
        ctx["finalized"] = True
        return _ok(_tool_finalize_cycle(None, ctx,
                                        summary=str(args.get("summary", ""))))

    tools = [get_corpus_coverage, map_coverage_to_functionality, generate_inputs,
             hunt, control_sweep, validate_candidates_tool, trace_to_target,
             finalize_cycle]
    server = create_sdk_mcp_server(name=SERVER_NAME, version="1.0.0", tools=tools)
    names = [f"mcp__{SERVER_NAME}__{n}" for n in
             ("get_corpus_coverage", "map_coverage_to_functionality",
              "generate_inputs", "hunt", "control_sweep",
              "validate_candidates", "trace_to_target", "finalize_cycle")]
    return server, names


# --------------------------------------------------------------------------- #
# Persistence helpers
# --------------------------------------------------------------------------- #


def _persist_accepted(accepted) -> None:
    """Copy accepted inputs into accepted_dir, where the driver injects from.

    Copied, not moved: a later validate call rewrites staging, and an accepted
    file must survive that.
    """
    os.makedirs(CONFIG.accepted_dir, exist_ok=True)
    for path, _edges in accepted:
        name = os.path.basename(path)
        if already_accepted(name):
            continue
        try:
            with open(path, "rb") as fh:
                data = fh.read()
            out = os.path.join(CONFIG.accepted_dir,
                               f"hunt_{int(time.time())}_{name}")
            with open(out, "wb") as fh:
                fh.write(data)
        except OSError:
            continue


def _persist_staged() -> None:
    """Move whatever validate left in staging into accepted_dir."""
    staging = CONFIG.staging_dir
    if not os.path.isdir(staging):
        return
    os.makedirs(CONFIG.accepted_dir, exist_ok=True)
    for name in sorted(os.listdir(staging)):
        src = os.path.join(staging, name)
        if not os.path.isfile(src):
            continue
        if already_accepted(name):
            os.remove(src)
            continue
        try:
            shutil.move(src, os.path.join(CONFIG.accepted_dir,
                                          f"gen_{int(time.time())}_{name}"))
        except OSError:
            continue


def _remember_failure(ctx: dict, target_file: str, candidates) -> None:
    """Record a precondition that did not pan out, so later cycles skip it."""
    reasons = [c.reasoning for c in candidates if c.reasoning][:3]
    if not reasons:
        return
    try:
        ctx["memory"].record_hypotheses(
            [f"{target_file}: {r}" for r in reasons])
    except Exception:  # noqa: BLE001 - memory is a nicety, never a gate
        pass
