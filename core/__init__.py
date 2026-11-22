"""Deterministic ground truth: running the target and measuring what it did.

Nothing in this package calls an LLM. Every answer here is reproducible —
which inputs exist, which edges they cover, which functions they reach,
whether a candidate is worth keeping. The LLM-backed layers (`analysis` for
interpretation, `strategy` for proposals) build on top of these facts.
"""

from .corpus import Seed, load_corpus, load_live_queue
from .snapshot import CoverageSnapshot, analyze
from .validate import Verdict, validate_candidates

__all__ = [
    "Seed", "load_corpus", "load_live_queue",
    "CoverageSnapshot", "analyze",
    "Verdict", "validate_candidates",
]
