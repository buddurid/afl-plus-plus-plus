"""Proposing what to try next — the LLM-backed layer.

Everything here turns facts from `core`/`analysis` into candidate inputs:

    research    a pre-campaign study of the target, written to durable notes
                that every later cycle reads instead of re-deriving them
    mapping     coverage -> dark features with gating preconditions
    generation  dark feature -> concrete candidate inputs
    structured  deterministic counterpart: rewrite harness header control
                fields on real seeds (no LLM, but the same job)

These are proposals, not decisions: nothing here is trusted until `core`
replays it and confirms it adds coverage.
"""

from .types import AttackSurface, Candidate, Hypothesis

__all__ = ["Candidate", "Hypothesis", "AttackSurface"]
