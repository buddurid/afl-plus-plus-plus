"""One agent cycle, run on the Claude Agent SDK (the Claude Code harness).

What this buys over the hand-rolled loops in `graph.py` / `react.py`:

  * The agent READS the target instead of being told about it. Previously the
    harness source was serialized into every generation prompt — repeatedly,
    at a fixed byte budget — and the pre-campaign research step paraphrased
    the byte layout for everyone downstream. That paraphrase was wrong in the
    last campaign (it claimed little-endian and size_t length prefixes; the
    harness is big-endian with backslash-newline framing), and nothing
    downstream could notice. Read/Grep removes the paraphrase from the path.

  * The deadline is ENFORCEABLE. The LangGraph router could only check the
    budget between tool calls, so a tool that started just inside the deadline
    ran as long as it liked — that is exactly how the last run lost both
    cycles and finalized neither. A PreToolUse hook refuses the call itself,
    at the only moment where refusing still helps.

  * Provider-agnostic by construction: the harness speaks the Anthropic wire
    format, and any endpoint serving it works. See `llm/provider.py`.

The WORKFLOW is unchanged. The campaign driver, the acceptance gate against
the live queue, and the deterministic tools are all the same; this module only
replaces the thing that decides which tool to call next.
"""

from __future__ import annotations

import asyncio
import os
import time
from typing import Any

from claude_agent_sdk import (AssistantMessage, ClaudeAgentOptions,
                              ClaudeSDKClient, HookMatcher, ResultMessage,
                              TextBlock, ToolUseBlock)

from ..config import CONFIG
from ..core import analyze
from ..llm.provider import ProviderError, cli_available, describe_provider, provider_env
from .brief import build_brief
from .context import set_cycle_context
from .memory import Memory
from .sdk_tools import build_fuzz_server

# --------------------------------------------------------------------------- #
# Prompts
# --------------------------------------------------------------------------- #

SDK_SYSTEM = """\
You are the orchestrator agent of an LLM-guided fuzzing system built on AFL++.
You run ONE cycle now, against a campaign that is fuzzing RIGHT NOW.

MISSION: reach DARK CODE — features of the target that the running campaign
never triggers. You are not maximising edge count. You are unlocking whole
behaviours that mutation cannot reach on its own.

WHAT COUNTS AS DARK CODE — read this carefully, it decides whether your
work is worth anything:
  * A NEVER-EXECUTED function is dark.
  * Specific UNCOVERED LINES inside a function that already runs are dark.
    Most of the remaining opportunity is here: a 600-line parser routine at
    89% coverage still has ~60 lines no input has ever reached.
  * A function the corpus already executes is NOT a target. Reaching it
    proves nothing and `hunt` will reject it.
  * A file with ZERO coverage is NOT a target either — this harness never
    calls into that subsystem, and no input you write can change that. It
    needs a different fuzz target.

HOW TO WORK:
1. Get coverage, then call map_coverage_to_functionality. It gives you
   never-executed functions AND, for partially-covered ones, the exact line
   ranges that never run.
2. CHOOSE A TARGET ON THE MERITS. What you get back is a SAMPLE from the top
   of the ranking, not the ranking itself — the order means nothing, and the
   first entry is not the recommended one. Weigh how much dark code a target
   holds against whether you can actually see, in the source, what gates it.
   `reachable_from_harness` false means NO input to this harness can reach it.
   `call_depth` is how many calls deep it sits. `prior_attempts` means an
   earlier cycle attacked it and failed — worth retrying only with a genuinely
   different precondition. Code an earlier cycle already unlocked has been
   removed from the list, so everything you see is still dark.
3. TRACE THE FLOW IF YOU NEED IT. trace_to_target(function) returns the call
   path from the harness entry and the FRONTIER: the exact call where coverage
   stops — a function that RUNS calling one that never does. The gate is
   inside that caller. Use this when you cannot tell from the source how the
   target is reached. Skip it when the source already makes that obvious;
   following a pre-computed path is not a substitute for understanding one.
4. READ THE SOURCE YOURSELF. You have Read, Grep and Glob over the target's
   source tree. Open the harness to learn exactly how it decodes its input,
   and read the EXACT uncovered lines you are aiming at to see what guards
   them. Never guess the input format — grep for the decoder and read it.
5. Form a PRECONDITION: the exact thing an input must contain or set for the
   gated code to run (a header flag, a required construct, an encoding, a
   size boundary).
6. Call `hunt` with specs that satisfy it, naming either dark `functions` or
   `target_lines`. It runs them under llvm-cov and tells you WHICH TARGETED
   FUNCTIONS OR LINES ACTUALLY EXECUTED. That is your feedback signal: if
   none did, your precondition was wrong — go back to the source and find
   out why, rather than retrying a variant of the same idea.
7. Call `finalize_cycle` ONLY when you are explicitly asked to wrap up. The
   cycle runs in stages; finishing one stage is not the end of the cycle.

IF THE BRIEF SAYS PLATEAUED: variants of what the corpus already holds are
not working. Switch to a never-executed function in a subsystem you have not
attacked, or use `control_sweep` — a feature gated behind a header flag is
one byte-mutation away from impossible and one sweep away from trivial.

ABOUT INPUTS: you never write encoded bytes. You describe an input in the
encoder's terms (header values, strings, text) and the framing is applied for
you. If a spec is rejected, read the error — it names what was missing.

BE ECONOMICAL WITH READS. Grep for the symbol you want and read the lines
around it. Do not read whole large files.
"""

STAGE_SURVEY = """\
Start the cycle. Get the corpus coverage, then map it to functionality to see
which subsystems are dark. Do not generate anything yet — report what you see
and name the one or two features that look most worth attacking.
"""

STAGE_HUNT = """\
Now unlock one of those features.

Read the harness decoder and the gating code for the feature you chose, form
the precondition, and call `hunt`. Use its reachability feedback: if the
targeted functions did not execute, go back to the source before trying again.
Prefer one feature understood properly over many guessed at.

If a feature is gated behind a header flag, `control_sweep` sets it across
real seeds deterministically — cheaper than authoring inputs by hand.
"""

STAGE_FINALIZE = """\
Wrap up now. Call finalize_cycle with a summary that states, concretely:
which precondition you tested, whether the targeted functions executed, and
what the next cycle should try instead. Be specific — this is the only thing
the next cycle inherits.
"""


# --------------------------------------------------------------------------- #
# Deadline enforcement
# --------------------------------------------------------------------------- #


def _make_deadline_hook(deadline: float, log):
    """Refuse tool calls once the cycle budget is spent.

    The router in the LangGraph path could only act between tool calls, which
    is too late: the call that overruns is the one already running. Refusing
    at PreToolUse means the agent is told "out of time" at the only moment it
    can still do something useful with that — namely finalize.
    """

    async def hook(input_data: dict[str, Any], tool_use_id: str | None,
                   context: Any) -> dict[str, Any]:
        name = str(input_data.get("tool_name", ""))
        if name.endswith("finalize_cycle"):
            return {}  # always allow the cycle to close
        remaining = deadline - time.monotonic()
        if remaining > 0:
            return {}
        log(f"deadline hook DENIED {name} (budget exhausted)")
        return {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": (
                    "Cycle budget exhausted. Stop work and call "
                    "finalize_cycle now with what you learned."),
            }
        }

    return hook


# --------------------------------------------------------------------------- #
# Options
# --------------------------------------------------------------------------- #


def build_options(ctx: dict, deadline: float, log) -> ClaudeAgentOptions:
    server, tool_names = build_fuzz_server(ctx)

    # Filesystem access is scoped to the TARGET's source tree, never the repo
    # root: the agent has no business reading its own implementation, the
    # corpus, or the run directory, and a narrow cwd is what keeps the context
    # cost of Read/Grep bounded.
    cwd = CONFIG.source_dir if (CONFIG.source_dir and
                                os.path.isdir(CONFIG.source_dir)) else None

    read_tools = ["Read", "Grep", "Glob"] if (CONFIG.sdk_source_access and cwd) else []
    if not cwd:
        log("no FUZZ_SOURCE_DIR: agent runs without source access")

    return ClaudeAgentOptions(
        model=None,  # comes from ANTHROPIC_MODEL in the provider env
        cwd=cwd,
        env=provider_env(),
        mcp_servers={"fuzz": server},
        allowed_tools=tool_names + read_tools,
        # Writing files would let the agent bypass the encoder and author raw
        # bytes, which is precisely the framing mistake the encoder exists to
        # prevent. Bash would let it touch the campaign.
        disallowed_tools=["Bash", "Write", "Edit", "NotebookEdit", "WebFetch",
                          "WebSearch", "Task"],
        system_prompt={"type": "preset", "preset": "claude_code",
                       "append": SDK_SYSTEM},
        # Do not inherit the operator's personal CLAUDE.md / settings: a
        # research tool has to behave the same on every machine.
        setting_sources=[],
        permission_mode="acceptEdits",
        max_turns=CONFIG.sdk_max_turns,
        hooks={"PreToolUse": [HookMatcher(hooks=[_make_deadline_hook(deadline, log)])]},
    )


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #


def _cycle_log(msg: str) -> None:
    path = os.environ.get("FUZZ_CYCLE_LOG", "")
    print(f"[sdk] {msg}", flush=True)
    if not path:
        return
    try:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(time.strftime("[%H:%M:%S] sdk: ") + msg + "\n")
    except OSError:
        pass


async def _drain(client: ClaudeSDKClient, ctx: dict, log) -> str:
    """Consume one stage's response, logging tool calls. Returns final text."""
    text_parts: list[str] = []
    async for message in client.receive_response():
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, ToolUseBlock):
                    ctx["steps"] = ctx.get("steps", 0) + 1
                    log(f"tool {block.name}")
                elif isinstance(block, TextBlock) and block.text.strip():
                    text_parts.append(block.text)
        elif isinstance(message, ResultMessage):
            usage = getattr(message, "usage", None) or {}
            ctx["turns"] = getattr(message, "num_turns", ctx.get("turns", 0))
            if isinstance(usage, dict):
                ctx["input_tokens"] = (ctx.get("input_tokens", 0)
                                       + int(usage.get("input_tokens") or 0))
                ctx["output_tokens"] = (ctx.get("output_tokens", 0)
                                        + int(usage.get("output_tokens") or 0))
    return "\n".join(text_parts)[-4000:]


async def _run(mem: Memory, deadline: float) -> dict:
    ctx: dict[str, Any] = {"memory": mem, "mode": "sdk"}
    set_cycle_context(ctx)

    snapshot = analyze()
    ctx["snapshot"] = snapshot

    options = build_options(ctx, deadline, _cycle_log)
    summary = ""

    async with ClaudeSDKClient(options=options) as client:
        # The workflow is pinned at the stage level and free-form inside a
        # stage: survey and finalize are not things worth letting the agent
        # decide about, but how to unlock a feature very much is.
        for label, prompt in (("survey", STAGE_SURVEY),
                              ("hunt", STAGE_HUNT),
                              ("finalize", STAGE_FINALIZE)):
            if label != "finalize" and time.monotonic() >= deadline:
                _cycle_log(f"skipping stage {label}: budget exhausted")
                continue
            # The gate the finalize tool checks: open it only for the last
            # stage, so an eager early call is declined instead of closing
            # the cycle while work remains.
            ctx["allow_finalize"] = (label == "finalize")
            if label == "survey":
                # Past failed hypotheses, plateau state and the research notes
                # ride in here, so the cycle starts knowing what already
                # didn't work rather than rediscovering it.
                prompt = (build_brief(mem, snapshot,
                                      max_steps=CONFIG.sdk_max_turns)
                          + "\n\n" + prompt)
            _cycle_log(f"stage {label}")
            await client.query(prompt)
            text = await _drain(client, ctx, _cycle_log)
            if label == "finalize":
                summary = text

    if not ctx.get("finalized"):
        # The agent stopped without closing the cycle: close it ourselves so
        # accepted inputs still reach the driver's injection step.
        from .sdk_tools import _persist_staged
        from .tools import _tool_finalize_cycle

        _cycle_log("agent did not finalize; forcing")
        ctx["allow_finalize"] = True
        _persist_staged()
        _tool_finalize_cycle(None, ctx, summary="(forced) agent did not finalize")

    return {
        "mode": "sdk",
        "steps": ctx.get("steps", 0),
        "turns": ctx.get("turns", 0),
        "forced_finalize": not ctx.get("finalized", False),
        "accepted": ctx.get("accepted_this_cycle", 0),
        "new_edges": ctx.get("new_edges_this_cycle", 0),
        "candidates": ctx.get("generated_total", 0),
        "input_tokens": ctx.get("input_tokens", 0),
        "output_tokens": ctx.get("output_tokens", 0),
        "summary": summary[:1000],
    }


def run_sdk_cycle(mem: Memory) -> dict:
    """Run one cycle on the Agent SDK. Synchronous, like the other modes."""
    CONFIG.ensure_dirs()
    if not cli_available():
        raise ProviderError(
            "the Claude Code CLI is not installed (the Agent SDK drives it). "
            "Install it, or set FUZZ_SDK_CLI_PATH.")

    _cycle_log(describe_provider())
    budget = CONFIG.cycle_budget_sec or 1000
    deadline = time.monotonic() + budget
    t0 = time.time()

    report = asyncio.run(_run(mem, deadline))
    report["duration_sec"] = round(time.time() - t0, 1)
    _cycle_log(f"cycle done: accepted={report['accepted']} "
               f"candidates={report['candidates']} steps={report['steps']}")
    return report
