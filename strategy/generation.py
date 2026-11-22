"""Generator Agent: LLM produces candidate inputs (neighbor or surface mode)."""

from __future__ import annotations

import base64
import binascii
import re
import time

from ..config import CONFIG
from ..core import CoverageSnapshot, Seed
from ..llm import LLM
from .encoders import encode_candidate, encoder_name, schema_hint
from .types import AttackSurface, Candidate, Hypothesis


NEIGHBOR_SYSTEM = """\
You are a fuzzing input generator. You are given existing seeds and coverage
hints about functionality that is CLOSE but not reached. Produce NEW input
files that are structural/semantic variants of the seeds, designed to hit
the hinted functionality: flip flags, change magic values, extend field
ranges, add boundary lengths (0, 1, -1, 0x7fffffff), alter encodings,
append/insert new sections.

Rules:
- Each input is at most {max_size} bytes.
- Inputs must be valid enough to parse, but push toward the uncovered logic.
- Diversity matters: do not output near-duplicates.

Respond ONLY with JSON:
{{
  "inputs": [
    {{
      "reasoning": "why this input might reach new code",
      "data_base64": "base64-encoded file content"
    }}
  ]
}}
Give exactly {count} inputs.
"""

SURFACE_SYSTEM = """\
You are a fuzzing input generator attacking an UNREACHED attack surface.
Coverage has plateaued; mutations of existing seeds no longer help.
You are given a description of a new attack surface (entry point, rationale,
input description) and examples of what the corpus already contains.

Produce inputs that match the attack surface description and are structurally
DIFFERENT from the existing corpus: new formats, new protocol states, new
field combinations, extreme boundary values.

Rules:
- Each input is at most {max_size} bytes.
- Inputs should be as valid as possible so the target's parsing runs deep.

Respond ONLY with JSON:
{{
  "inputs": [
    {{
      "reasoning": "why this input might reach the new surface",
      "data_base64": "base64-encoded file content"
    }}
  ]
}}
Give exactly {count} inputs.
"""


TARGET_SYSTEM = """\
You generate fuzzing inputs that make execution REACH specific uncovered code.

You are given the input format the harness consumes, the uncovered functions
and their source, and one corpus input that is already format-correct.

Method:
  1. State the precondition that gates the uncovered code, in the program's own
     terms (a flag/field the harness reads, a required construct, an encoding,
     a size boundary, a chunk split).
  2. Build the input that satisfies it.

{schema_hint}

Rules:
- Each input is at most {max_size} bytes. Stay well under it: a small input
  that reaches the code is worth more than a large one, and the fuzzer grows
  it from there.
- Vary the construct you use across inputs, not just bytes.
- Answer directly. Do not deliberate at length; a straightforward input that
  satisfies the precondition is what is wanted.

Respond ONLY with JSON, and keep every reasoning string under 15 words:
{{
  "precondition": "the condition you believe gates this code",
  "inputs": [
    {{"reasoning": "why this reaches the target", {example_fields}}}
  ]
}}
Give exactly {count} input(s).
"""


EXAMPLE_FIELDS = {
    "raw": '"text": "the input"',
    "header_strings": '"header": [0, 0, 0], "strings": ["name", "the document"]',
}


def _decode(data_b64: str, max_size: int | None = None) -> bytes | None:
    """Decode a model-supplied base64 string into input bytes.

    Deliberately tolerant. A response that was cut off mid-string still
    carries usable bytes, and models pad, wrap and whitespace base64
    inconsistently — rejecting all of that outright turned recoverable
    responses into "the generator produced nothing".
    """
    if not isinstance(data_b64, str):
        return None
    # Models wrap base64 across lines and sometimes fence it.
    cleaned = "".join(data_b64.split())
    if not cleaned:
        return None

    raw = _b64_decode_tolerant(cleaned)
    if not raw:
        return None

    limit = max_size or CONFIG.max_input_size
    if len(raw) > limit:
        # Truncating a too-long input keeps a usable prefix rather than
        # discarding the model's work entirely.
        raw = raw[:limit]
    return raw or None


def _b64_decode_tolerant(cleaned: str) -> bytes:
    """Decode base64, recovering from truncation and bad padding."""
    # Strict first: the common case, and it validates the alphabet.
    try:
        return base64.b64decode(cleaned, validate=True)
    except (binascii.Error, ValueError):
        pass

    # Drop characters outside the base64 alphabet, then retry at the longest
    # length that can decode (a truncated string is rarely a multiple of 4).
    filtered = re.sub(r"[^A-Za-z0-9+/=]", "", cleaned).rstrip("=")
    for end in range(len(filtered) - len(filtered) % 4, 0, -4):
        try:
            return base64.b64decode(filtered[:end] + "=" * (-end % 4),
                                    validate=False)
        except (binascii.Error, ValueError):
            continue
    return b""


def _render_seeds(seeds: list[Seed]) -> str:
    """Render seeds with a bounded byte-level preview AND base64.

    The escaped preview lets the LLM see the real framing (control fields,
    delimiters, length prefixes) that base64 hides — essential when the input
    format uses non-printable structure. Previews are capped so prompts stay
    within provider request-time limits.
    """
    lines = []
    budget = CONFIG.seed_preview_bytes
    for s in seeds:
        data = s.data[:CONFIG.max_input_size]
        head = data[:budget]
        b64 = base64.b64encode(head).decode()
        esc = head.decode("latin-1").encode("unicode_escape").decode()
        more = "" if len(data) <= budget else f" …(+{len(data)-budget} bytes)"
        lines.append(
            f"--- seed {s.name} ({len(s.edges)} edges, {len(data)} bytes) ---\n"
            f"first bytes (escaped, \\\\xNN = non-printable): {esc}{more}\n"
            f"base64(first {len(head)}B): {b64}")
    return "\n".join(lines)


def generate_neighbors(
    llm: LLM, snap: CoverageSnapshot, hypotheses: list[Hypothesis]
) -> list[Candidate]:
    """Neighbor mode: variants of existing seeds targeting near-miss edges."""
    hints = "\n".join(f"{i+1}. {h.render()}" for i, h in enumerate(hypotheses))
    user = f"""\
EXISTING SEEDS:
{_render_seeds(snap.top_seeds(CONFIG.max_seed_samples))}

NEAR-MISS FUNCTIONALITY TO TARGET:
{hints or "(no specific hints — explore around the seeds)"}

Generate {CONFIG.gen_batch_size} new inputs as base64.
"""
    data = llm.chat_json(
        NEIGHBOR_SYSTEM.format(max_size=CONFIG.max_input_size, count=CONFIG.gen_batch_size),
        user,
    )
    out: list[Candidate] = []
    for item in data.get("inputs", []):
        raw = _decode(item.get("data_base64", ""))
        if raw is not None:
            out.append(Candidate(data=raw, reasoning=item.get("reasoning", "")))
    return out


def generate_for_surface(
    llm: LLM, snap: CoverageSnapshot, surfaces: list[AttackSurface]
) -> list[Candidate]:
    """Surface mode: structurally new inputs for a plateaued corpus."""
    per_surface = max(1, CONFIG.gen_batch_size // max(1, len(surfaces)))
    out: list[Candidate] = []

    for surface in surfaces:
        user = f"""\
ATTACK SURFACE:
name: {surface.name}
entry_point: {surface.entry_point}
rationale: {surface.rationale}
input description: {surface.input_description}

INPUTS THE CORPUS ALREADY CONTAINS (do not reproduce these shapes):
{_render_seeds(snap.top_seeds(min(3, CONFIG.seed_preview_count)))}

Generate {per_surface} new inputs as base64.
"""
        try:
            data = llm.chat_json(
                SURFACE_SYSTEM.format(max_size=CONFIG.max_input_size, count=per_surface),
                user,
            )
        except Exception:
            continue
        for item in data.get("inputs", []):
            raw = _decode(item.get("data_base64", ""))
            if raw is not None:
                out.append(Candidate(data=raw, reasoning=f"[{surface.name}] {item.get('reasoning', '')}"))
    return out


def _harness_source() -> str:
    """Return the fuzz harness source together with the local sources it
    #includes, so the LLM can deduce the exact input format (header fields,
    framing, any length prefixes) by reading the helper functions the harness
    calls.

    Nothing about the format is hardcoded: the harness's own `#include "..."`
    directives are followed (see agent/harness.py), which pulls in the local
    helper definitions. Bounded in size (FUZZ_HARNESS_CONTEXT_BYTES) so the
    generation request stays within provider request-time limits.
    """
    from ..analysis.harness import load_harness_context

    text = load_harness_context(CONFIG.harness_file,
                                total_budget=CONFIG.harness_context_bytes)
    return text or ""




def _format_context() -> str:
    """What the input format is, preferring the durable research notes.

    The pre-campaign research step already read the harness and wrote down the
    byte layout. Re-sending the harness source on every generation call costs
    thousands of prompt tokens to re-derive a fact we have written down — and
    was large enough that providers dropped the request. Fall back to the
    harness source only when no notes exist.
    """
    try:
        from .research import load_research

        notes = load_research() or {}
    except Exception:  # noqa: BLE001 - notes are an optimisation, never required
        notes = {}

    parts: list[str] = []
    if notes.get("program"):
        parts.append(f"PROGRAM: {notes['program']}")
    if notes.get("input_format"):
        parts.append("INPUT FORMAT (authoritative — every input must match it):\n"
                     f"{notes['input_format']}")

    if parts:
        return "\n".join(parts)

    harness = _harness_source()
    if harness:
        return ("FUZZ HARNESS + INCLUDED HELPERS (this defines the input "
                f"format — read every byte it consumes):\n{harness}")
    return ""


def _feature_hint(target: dict) -> str:
    """The researched recipe for this target's functions, if we have one.

    Matches the dark features found during research against the functions this
    target wants to reach, so the generator gets the precondition and recipe
    somebody already worked out instead of re-deriving them.
    """
    try:
        from .research import load_research

        features = (load_research() or {}).get("dark_features") or []
    except Exception:  # noqa: BLE001
        return ""

    wanted = {str(n).split(":")[-1] for n in target.get("unreached_functions", [])}
    if not wanted:
        return ""

    for feature in features:
        if not isinstance(feature, dict):
            continue
        names = {str(f).split(":")[-1] for f in (feature.get("functions") or [])}
        if not names & wanted:
            continue
        return (f"RESEARCHED RECIPE for '{feature.get('feature', '?')}' "
                f"[{feature.get('confidence', '?')} confidence]\n"
                f"  gate:   {feature.get('precondition', '?')}\n"
                f"  recipe: {feature.get('recipe', '?')}")
    return ""


def _generation_max_tokens(count: int, candidate_bytes: int) -> int:
    """Response-token ceiling that can hold the answer AND the thinking.

    On a reasoning endpoint, hidden reasoning tokens are spent from this same
    allowance, and they dominate: a measured Kimi call on a generation prompt
    burned ~16.4k reasoning tokens before emitting its first output character.
    With max_tokens=4096 the model therefore returned finish_reason="length"
    and an EMPTY body — which looks exactly like a provider fault and was the
    reason generation produced nothing at all.

    So the budget is reasoning headroom (FUZZ_LLM_REASONING_TOKENS) plus room
    for the payload itself.
    """
    payload_chars = count * candidate_bytes * 2   # hex is the costliest form
    needed = CONFIG.llm_reasoning_tokens + payload_chars // 2 + 1024
    return max(CONFIG.llm_max_tokens, needed)


def _target_prompt(target: dict, snap: CoverageSnapshot, count: int,
                   candidate_bytes: int) -> str:
    """The user message for one generation request."""
    entry_points = ", ".join(target.get("entry_points", [])) or "(none identified)"
    unreached = ", ".join(target.get("unreached_functions", [])) or "(none)"
    source = (target.get("source") or "")[:CONFIG.target_source_bytes]
    example = _render_seeds(snap.top_seeds(1))

    blocks = [_format_context()]
    hint = _feature_hint(target)
    if hint:
        blocks.append(hint)
    blocks.append(
        f"TARGET SUBSYSTEM: {target.get('file', '?')} "
        f"({target.get('pct', 0)}% line coverage, "
        f"{target.get('dark_lines', 0)} dark lines)\n"
        f"UNCOVERED ENTRY POINTS: {entry_points}\n"
        f"UNREACHED FUNCTIONS: {unreached}")
    blocks.append(f"SOURCE OF THE UNCOVERED CODE:\n{source}")
    if example:
        blocks.append("A CORPUS INPUT WITH CORRECT FRAMING (match its shape, "
                      f"go beyond its content):\n{example}")
    blocks.append(f"Construct {count} input(s) of at most {candidate_bytes} "
                  f"bytes each that reach the uncovered code. Reply JSON only.")
    return "\n\n".join(b for b in blocks if b)


def generate_for_target(llm: LLM, target: dict, snap: CoverageSnapshot,
                        count: int | None = None) -> tuple[str, list[Candidate]]:
    """Generate inputs aimed at ONE dark subsystem/feature.

    `target` comes from analysis.subsystems.dark_feature_targets(): it carries
    the uncovered functions, their source excerpt and the coverage %.

    Candidates are produced a FEW PER CALL rather than all at once. A single
    request for a whole batch of base64 blobs cannot fit in the response token
    budget, so it comes back truncated or (on reasoning endpoints) empty —
    which is what made this function return nothing at all. Looping small
    requests keeps every response comfortably inside the budget and means a
    failure costs one chunk instead of the entire target.

    Returns (precondition, candidates). Never raises: when the provider is
    unusable it falls back to deterministic candidates so the hunt still has
    something to test.
    """
    count = count or CONFIG.gen_batch_size
    per_call = max(1, min(CONFIG.gen_per_call, count))
    candidate_bytes = min(CONFIG.gen_candidate_bytes, CONFIG.max_input_size)
    deadline = time.monotonic() + CONFIG.gen_budget_sec

    system = TARGET_SYSTEM.format(
        max_size=candidate_bytes, count=per_call,
        schema_hint=schema_hint(),
        example_fields=EXAMPLE_FIELDS.get(encoder_name(), EXAMPLE_FIELDS["raw"]))
    max_tokens = _generation_max_tokens(per_call, candidate_bytes)

    out: list[Candidate] = []
    seen: set[bytes] = set()
    precondition = ""
    failures = 0
    last_error: Exception | None = None

    while len(out) < count and failures < CONFIG.gen_max_failures:
        remaining = time.monotonic()
        if remaining > deadline:
            break
        want = min(per_call, count - len(out))
        call_deadline = min(deadline, remaining + CONFIG.gen_call_timeout_sec)

        try:
            # attempts=1: the retry budget lives in THIS loop, where a failure
            # costs one small chunk. Retrying inside the call as well would
            # multiply wall time against the same unusable provider window.
            data = llm.chat_json(
                system,
                _target_prompt(target, snap, want, candidate_bytes),
                attempts=1,
                deadline=call_deadline,
                max_tokens=max_tokens,
            )
        except Exception as e:  # noqa: BLE001 - provider errors are opaque
            last_error = e
            failures += 1
            continue

        if not isinstance(data, dict):
            failures += 1
            continue

        precondition = precondition or (data.get("precondition") or "")
        new = _collect_candidates(data, candidate_bytes, seen)
        if new:
            out.extend(new)
            failures = 0          # progress resets the failure budget
        else:
            failures += 1

    if not out:
        _log_failure(target, last_error)
        out = deterministic_candidates(snap, count)
        if out:
            precondition = precondition or "(deterministic fallback)"

    return precondition, out[:count]


def _collect_candidates(data: dict, candidate_bytes: int,
                        seen: set[bytes]) -> list[Candidate]:
    """Decode one response's inputs, skipping duplicates."""
    out: list[Candidate] = []
    for item in data.get("inputs") or []:
        if not isinstance(item, dict):
            continue
        raw = encode_candidate(item, max_size=candidate_bytes)
        if raw is None or raw in seen:
            continue
        seen.add(raw)
        out.append(Candidate(data=raw, reasoning=str(item.get("reasoning", ""))))
    return out


def deterministic_candidates(snap: CoverageSnapshot,
                             count: int) -> list[Candidate]:
    """Candidates built without the LLM, for when the provider is unusable.

    Rewrites the harness's header control field across real seeds. That is the
    one structural edit we can make correctly from configuration alone, and it
    is exactly the edit byte mutation almost never makes coherently — so it
    remains worth trying even when it is the only option left.

    Returns [] when no harness header is configured; the caller then simply
    has no candidates, which is honest.
    """
    from .structured import configured_options, control_sweep, default_control_field

    if CONFIG.harness_header_bytes <= 0:
        return []
    values = configured_options()
    if not values:
        return []

    offset, width = default_control_field()
    seeds = snap.top_seeds(CONFIG.harness_sweep_seeds)
    return control_sweep(seeds, CONFIG.harness_header_bytes, values,
                         offset=offset, width=width)[:count]


def _log_failure(target: dict, error: Exception | None) -> None:
    import logging

    logging.getLogger(__name__).warning(
        "generate_for_target(%s) produced no candidates%s",
        target.get("file", "?"),
        f": {type(error).__name__}: {str(error)[:200]}" if error else "",
    )
