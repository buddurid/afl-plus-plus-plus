"""Deterministic interpretation of raw coverage.

Turns an llvm-cov digest into something a reasoning step can act on: per-file
subsystems ranked by how much code is dark, the entry points of each, real
source excerpts of unreached functions, and the harness's include graph (which
defines what the input format even is).

Like `core`, this package calls no LLM — it only decides what is worth showing
one.
"""

from .subsystems import (Subsystem, behavior_brief, build_subsystems,
                         dark_feature_targets, extract_function_source,
                         rank_subsystems)

__all__ = [
    "Subsystem", "build_subsystems", "rank_subsystems",
    "extract_function_source", "behavior_brief", "dark_feature_targets",
]
