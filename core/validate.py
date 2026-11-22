"""Candidate validation: keep only inputs that actually add coverage.

This is the gate between "the LLM produced something" and "the campaign gets
it". A candidate is accepted only when it contributes at least one edge that
`known_edges` does not already contain — and `known_edges` is seeded from a
snapshot that includes the live campaign queue, so acceptance means the input
beats everything the running fuzzer has.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from ..config import CONFIG
from ..utils.hashing import short_digest
from .edges import run_showmap
from .target import gcov_argv


@dataclass
class Verdict:
    path: str
    accepted: bool
    new_edges: int
    total_edges: int
    reasoning: str = ""


def validate_candidates(candidates, known_edges: set[int],
                        staging_dir: str | None = None):
    """Write candidates to staging and replay each through the target.

    Returns (accepted, verdicts, updated_known_edges) where `accepted` is a
    list of (path, edges). Rejected candidates are removed from staging so it
    only ever holds inputs worth keeping.
    """
    staging = staging_dir or CONFIG.staging_dir
    os.makedirs(staging, exist_ok=True)

    accepted: list[tuple[str, frozenset[int]]] = []
    verdicts: list[Verdict] = []
    known = set(known_edges)
    accepted_paths: set[str] = set()
    seen: set[bytes] = set()
    budget = CONFIG.validate_budget

    for cand in candidates:
        if len(verdicts) >= budget:
            break
        # Identical bytes cannot produce different coverage, so replaying a
        # duplicate only spends budget. Generators do emit repeats.
        if cand.data in seen:
            continue
        seen.add(cand.data)

        # Content-addressed, not positional: positional names meant a second
        # validate call in the same cycle reused cand_00000.bin and silently
        # overwrote the first call's accepted file with different content,
        # leaving the recorded path pointing at the wrong input.
        path = os.path.join(staging, f"cand_{short_digest(cand.data)}.bin")
        with open(path, "wb") as fh:
            fh.write(cand.data)

        edges, failed = run_showmap(path)
        new = edges - known

        if failed and not edges:
            verdict = Verdict(path, False, 0, len(edges),
                              "target failed/hung with no coverage")
        elif new:
            detail = f"adds {len(new)} new edge(s)"
            functions = _functions_for(path)
            if functions:
                detail += f", functions=[{', '.join(functions)}]"
            verdict = Verdict(path, True, len(new), len(edges), detail)
            known |= new
            accepted.append((path, edges))
            accepted_paths.add(path)
        else:
            verdict = Verdict(path, False, 0, len(edges), "no new coverage")

        verdicts.append(verdict)
        # Never delete a path already accepted: content addressing means a
        # later rejected candidate can resolve to the same filename.
        if not verdict.accepted and path not in accepted_paths:
            try:
                os.remove(path)
            except OSError:
                pass

    return accepted, verdicts, known


def _functions_for(input_path: str) -> list[str]:
    """Best-effort function attribution for an accepted input, via gcov.

    Returns [] when no gcov build is configured — this is a nicety for the
    verdict text, never a gate.
    """
    if not CONFIG.gcov_build_dir:
        return []
    try:
        from ..analysis.gcov import run_with_gcov

        argv, _feed_stdin = gcov_argv(input_path)
        result = run_with_gcov(argv)
        return result.function_names if result else []
    except Exception:  # noqa: BLE001 - attribution must never fail validation
        return []
