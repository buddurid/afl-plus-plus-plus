"""The mission brief: what the agent is told at the start of a cycle.

Two pieces live here — the system prompt that defines the agent's job, and
`build_brief`, which assembles the per-cycle user message from coverage
numbers, plateau status, past failures and the durable research notes.

This is the single injection point for the research notes, so every execution
path (ReAct loop and LangGraph alike) starts a cycle already knowing the
target instead of re-deriving it.
"""

from __future__ import annotations

import time

from ..config import CONFIG
from .memory import Memory


AGENT_SYSTEM = """\
You are the orchestrator agent of an LLM-guided fuzzing system built on AFL++.
You run one CYCLE now, autonomously, by choosing which tools to call and when.

MISSION: reach DARK CODE — subsystems and features of the target that the
current campaign never triggers. You are not maximising raw edge count; you
are unlocking whole behaviours that are currently unreachable by mutation.

THINK IN TERMS OF BEHAVIOUR AND FEATURES, NOT EDGES:
- Do not just ask "what edges are missing". Ask "what does this program DO
  that we never see it do?" — name the untriggered capability in words.
- Read the source you are given. For each dark subsystem, identify the exact
  PRECONDITION that gates entry (a control/option flag, a required construct
  in the input, an external reference, an encoding, a size/alignment
  boundary, a multi-chunk split) and produce the INPUT that satisfies it.
- Fuzz inputs are usually STRUCTURED: a header of control fields then a body.
  A feature is often gated by a header bit/field, not the body alone.
- Prefer inputs that are VALID enough to drive the target deep (so the gated
  code actually runs) over random bytes.

YOUR TOOLSET:
- get_corpus_coverage: real edge data for the current corpus.
- hunt: DIRECTED hunt — the primary weapon. It picks unreached in-scope
  features, reads their source, constructs an input that reaches each one,
  validates against the live campaign, and STOPS as soon as a feature is
  unlocked. It loops over several dark features by itself; if all fail it
  reports which preconditions were wrong.
- map_coverage_to_functionality: reads the coverage digest + source, and
  returns DARK FEATURES with their gating preconditions and input recipes.
- propose_new_attack_surfaces: whole new input classes when plateaued.
- generate_inputs(strategy): LLM-authored candidates ("neighbor"/"surface").
- control_sweep: convert a feature hypothesis into concrete inputs by setting
  the harness HEADER control field on real seeds, keeping their body valid. Use
  this for features gated behind header bits/control fields — byte mutation
  almost never sets those coherently. (The header layout is configured per
  target; read the harness source to know which field to set.)
- validate_candidates: ground truth — a candidate is accepted ONLY if it adds
  edges the ENTIRE live campaign does not already have.
- finalize_cycle(summary): persist results. REQUIRED to end the cycle.

DECISION GUIDELINES (you decide, these are not hard rules):
- Ground yourself first: get_corpus_coverage before reasoning.
- THEN PREFER hunt: it is the whole point — reach specific unreached features
  by reasoning about their code, not by guessing. Call hunt once or twice.
- hunt stops early on success. If it reports "unlocked", you are DONE for this
  cycle — call finalize_cycle immediately (the fuzzer will mutate the rest).
- If hunt finds nothing, that is real signal: read its "attempts" and the
  failed preconditions, then call it again with a different max_targets, or
  use control_sweep for a header-gated feature, or map_coverage_to_functionality
  to get fresh recipes. Change your precondition each round; never repeat it.
- Budget your effort: a few well-targeted, validated attempts beat many blind
  ones. When satisfied, call finalize_cycle with an honest summary of which
  FEATURE you tried to unlock and whether it worked.

CONTEXT YOU WILL RECEIVE: coverage numbers, dark-feature analysis, plateau
status from past cycles, and hypotheses that previously failed. Use it to avoid
repeating failed strategies.
"""


def build_brief(mem: Memory, snapshot, max_steps: int | None = None) -> str:
    """Initial user message: everything the agent needs to plan its cycle.

    `max_steps` is the action budget of the execution path that is calling,
    because the paths do not share one. The LangGraph and ReAct loops are
    bounded by FUZZ_AGENT_MAX_STEPS; the Agent SDK path is bounded by
    FUZZ_SDK_MAX_TURNS, which is far larger. Defaulting to the former and
    quoting it to the SDK agent understated its budget several-fold.

    The brief is shared by every path, so it must not name tools: the three
    paths expose different toolsets, and the plateau advice used to tell the
    agent to call `propose_new_attack_surfaces`, which does not exist in SDK
    mode. Strategy is described instead, and each path's own system prompt
    maps it onto the tools that path actually has.
    """
    plateau = mem.is_plateaued()
    recent = mem.summary()
    failed = getattr(mem, "_data", {}).get("failed_hypotheses", [])
    failed_txt = "\n".join(f"- {h}" for h in failed[-10:]) if failed else "(none)"
    # What WORKED. Without this the agent only ever inherits its own failures,
    # and re-derives the same winning target cycle after cycle.
    try:
        unlocked_txt = mem.unlocked_summary()
    except Exception:  # noqa: BLE001 - an older memory file has no ledger
        unlocked_txt = "(none yet)"
    # Durable pre-campaign research notes (codebase + harness understanding).
    try:
        from ..strategy.research import research_brief
        notes = research_brief()
    except Exception:
        notes = ""
    notes_block = f"\n{notes}\n" if notes else ""
    budget = max_steps if max_steps is not None else CONFIG.agent_max_steps
    return f"""\
CYCLE BRIEF — {time.strftime('%Y-%m-%d %H:%M:%S')}

CORPUS: {len(snapshot.seeds)} seeds, {snapshot.num_edges} edges currently covered.
{notes_block}
PLATEAU STATUS: {"PLATEAUED — recent cycles produced almost no new edges. Variants of what the corpus already contains are not working; go after a WHOLLY NEW input class or a feature gated behind a condition no current seed satisfies." if plateau else "not plateaued — exploring near misses around current coverage is still viable."}

RECENT CYCLES:
{recent}

PREVIOUSLY FAILED HYPOTHESES (do not repeat these verbatim):
{failed_txt}

ALREADY UNLOCKED BY AN EARLIER CYCLE (proved reachable — attacking these
again proves nothing, and they have been withheld from the target lists):
{unlocked_txt}

Begin your cycle. Ground yourself with tools, iterate, and call
finalize_cycle when done. You have at most {budget} actions.
"""
