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
import shutil
import time
from typing import Any

from claude_agent_sdk import create_sdk_mcp_server, tool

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
# order, delimiters) is applied by the configured encoder, so the agent never
# computes an encoding and cannot get the framing wrong.
SPEC_SCHEMA = {
    "type": "object",
    "properties": {
        "specs": {
            "type": "array",
            "description": "Inputs to build, in the encoder's own terms.",
            "items": {
                "type": "object",
                "properties": {
                    "header": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "One integer per configured header "
                                       "field, in order. Widths and byte "
                                       "order are applied for you.",
                    },
                    "strings": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Strings written after the header, in "
                                       "order. Delimiters are applied for you.",
                    },
                    "text": {"type": "string",
                             "description": "Payload as text (alternative to "
                                            "`strings`)."},
                    "hex": {"type": "string",
                            "description": "Payload as lowercase hex, for "
                                           "binary formats."},
                    "url": {"type": "string",
                            "description": "Document name, when the format "
                                           "carries one."},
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
            "description": "Specific unreached functions being targeted. "
                           "Reachability is reported per function.",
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
                f"spec[{i}]: produced no bytes — supply `strings`, `text` or `hex`")
            continue
        candidates.append(Candidate(data=data,
                                    reasoning=str(spec.get("reasoning", ""))[:400]))
    return candidates, problems


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #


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
          "Dark subsystems: file paths, coverage percentage and unreached "
          "function names. Returns NO source text — open the files you care "
          "about with Read/Grep yourself.",
          {"type": "object",
           "properties": {"limit": {"type": "integer",
                                    "description": "How many subsystems "
                                                   "(default from config)."}}})
    async def map_coverage_to_functionality(args: dict[str, Any]) -> dict[str, Any]:
        snap = ctx.get("snapshot")
        if snap is None:
            snap = analyze()
            ctx["snapshot"] = snap
        oc = getattr(snap, "ossfuzz_coverage", None)
        if oc is None:
            return _ok({"error": "no llvm-cov digest — set FUZZ_OSSFUZZ_REPORT_DIR"})

        limit = args.get("limit") or CONFIG.hunt_max_targets
        targets = dark_feature_targets(oc, CONFIG.source_dir, limit=int(limit),
                                       harness_file=CONFIG.harness_file)
        # Strip the source blob: the agent has Read/Grep and a file path is
        # four orders of magnitude cheaper than an excerpt it may not need.
        slim = [{k: v for k, v in t.items() if k != "source"} for t in targets]
        for t in slim:
            t["source_path"] = os.path.join(CONFIG.source_dir, t["file"]) \
                if CONFIG.source_dir else t["file"]
        ctx["dark_targets"] = {t["file"]: t for t in targets}
        return _ok({
            "harness_file": CONFIG.harness_file,
            "source_dir": CONFIG.source_dir,
            "input_encoding": schema_hint(),
            "dark_subsystems": slim,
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
          "Build inputs from specs, RUN them, and report which targeted dark "
          "functions they actually reached, then validate the ones that did. "
          "This is the primary weapon: it tells you whether your precondition "
          "was right, not just whether bytes were produced.",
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

        target_file = str(args.get("target_file") or "")
        wanted = {short_name(n) for n in (args.get("functions") or [])}
        if not wanted and target_file:
            known = ctx.get("dark_targets", {}).get(target_file, {})
            wanted = {short_name(n) for n in known.get("unreached_functions", [])}

        ctx["generated_total"] = ctx.get("generated_total", 0) + len(candidates)

        # --- did it actually reach the code? -------------------------------
        reached: list[str] = []
        replay_error = ""
        if cover_replay.available() and wanted:
            tmp = make_scratch_dir("hunt_")
            try:
                paths = []
                for j, c in enumerate(candidates[:CONFIG.hunt_replay_max]):
                    p = os.path.join(tmp, f"c{j:04d}.bin")
                    with open(p, "wb") as fh:
                        fh.write(c.data)
                    paths.append(p)
                covered = cover_replay.run_coverage(paths)
                reached = sorted(wanted & covered)
            except cover_replay.CoverageReplayError as e:
                replay_error = str(e)[:200]
            finally:
                shutil.rmtree(tmp, ignore_errors=True)

        # Only spend edge-validation budget when the function gate was passed
        # (or when we have no way to check it).
        gate_open = bool(reached) or not wanted or not cover_replay.available()
        result: dict[str, Any] = {
            "built": len(candidates),
            "problems": problems,
            "targeted_functions": sorted(wanted),
            "reached_functions": reached,
            "replay_error": replay_error,
        }

        if not gate_open:
            result["accepted"] = 0
            result["verdict"] = ("precondition WRONG — none of the targeted "
                                 "functions executed. Re-read the gating "
                                 "condition in the source and try a different "
                                 "precondition.")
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
            result["verdict"] = (f"UNLOCKED — reached {', '.join(reached) or 'new edges'} "
                                 f"and beat the live campaign")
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
          "Deterministically rewrite the harness header control field across "
          "real corpus seeds, keeping their bodies valid. Use for features "
          "gated behind a header flag, which mutation rarely sets coherently.",
          {"type": "object",
           "properties": {
               "option_values": {"type": "array", "items": {"type": "integer"},
                                 "description": "Values to write into the field."},
               "offset": {"type": "integer", "description": "Field offset in bytes."},
               "width": {"type": "integer", "description": "Field width in bytes."},
           }})
    async def control_sweep(args: dict[str, Any]) -> dict[str, Any]:
        return _ok(_tool_control_sweep(None, ctx,
                                       option_values=args.get("option_values"),
                                       offset=args.get("offset"),
                                       width=args.get("width")))

    @tool("validate_candidates",
          "Replay everything staged against the target. A candidate is "
          "accepted ONLY if it adds an edge the entire live campaign lacks.",
          {"type": "object", "properties": {}})
    async def validate_candidates_tool(args: dict[str, Any]) -> dict[str, Any]:
        result = _tool_validate(None, ctx)
        if isinstance(result, dict) and result.get("accepted"):
            _persist_staged()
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
             hunt, control_sweep, validate_candidates_tool, finalize_cycle]
    server = create_sdk_mcp_server(name=SERVER_NAME, version="1.0.0", tools=tools)
    names = [f"mcp__{SERVER_NAME}__{n}" for n in
             ("get_corpus_coverage", "map_coverage_to_functionality",
              "generate_inputs", "hunt", "control_sweep",
              "validate_candidates", "finalize_cycle")]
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
