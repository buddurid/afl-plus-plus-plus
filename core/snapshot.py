"""A coverage snapshot: what the current corpus reaches, right now.

`analyze()` is the entry point every cycle starts from. It unions three
layers, each optional beyond the first:

  1. edge coverage per seed (afl-showmap) — always present
  2. function/line coverage from a gcov build (FUZZ_GCOV_BUILD_DIR)
  3. function coverage from an OSS-Fuzz llvm-cov digest
     (FUZZ_OSSFUZZ_REPORT_DIR) — precomputed, no per-input execution

Layer 3 is what the dark-feature analysis in `agent.analysis` runs on.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..config import CONFIG
from .corpus import Seed, load_corpus, load_live_queue
from .edges import (SIGNAL_SAMPLE, assert_signal, cache_key, load_cache, run_showmap,
                    save_cache)


@dataclass
class CoverageSnapshot:
    seeds: list[Seed] = field(default_factory=list)
    all_edges: set[int] = field(default_factory=set)
    # Optional gcov-backed function/line coverage (funcs_coverage.SourceCoverage).
    source_coverage: object | None = None
    # Optional llvm-cov function coverage (digest.OssfuzzCoverage).
    ossfuzz_coverage: object | None = None

    @property
    def num_edges(self) -> int:
        return len(self.all_edges)

    def top_seeds(self, n: int) -> list[Seed]:
        """Seeds ranked by edge count, most coverage first."""
        return sorted(self.seeds, key=lambda s: len(s.edges), reverse=True)[:n]

    def render_context(self) -> str:
        """Full context block for LLM prompts: edges + functions/lines."""
        parts = [
            f"total corpus seeds: {len(self.seeds)}",
            f"total edges covered: {self.num_edges}",
        ]
        if self.source_coverage is not None:
            parts.append("FUNCTION/LINE COVERAGE (gcov):")
            parts.append(self.source_coverage.render_for_llm())
        if self.ossfuzz_coverage is not None:
            parts.append("FUNCTION COVERAGE (oss-fuzz llvm-cov):")
            parts.append(self.ossfuzz_coverage.render_for_llm())
        return "\n".join(parts)


def analyze(corpus_dir: str | None = None) -> CoverageSnapshot:
    """Build a full coverage snapshot of the current corpus."""
    snap = CoverageSnapshot()

    for path, data, edges in _seed_coverage(corpus_dir):
        snap.seeds.append(Seed(path=path, data=data, edges=edges))
        snap.all_edges |= edges

    if CONFIG.gcov_build_dir and snap.seeds:
        snap.source_coverage = _gcov_layer(snap)

    if CONFIG.ossfuzz_report_dir:
        from ..analysis.digest import load_ossfuzz_coverage

        snap.ossfuzz_coverage = load_ossfuzz_coverage()

    return snap


def _seed_coverage(corpus_dir: str | None):
    """Yield (path, data, edges) for every input, using the showmap cache."""
    cache = load_cache()
    dirty = False

    # Base corpus first, then the live campaign queue, so "accepted" means
    # beats the whole running campaign rather than just the static seed set.
    paths = list(load_corpus(corpus_dir))
    seen_blobs: set[bytes] = set()
    for path in paths:
        try:
            with open(path, "rb") as fh:
                seen_blobs.add(fh.read(4096))
        except OSError:
            continue
    paths += load_live_queue(seen=seen_blobs)

    # Only freshly measured maps are judged: a cache hit proves nothing about
    # whether the target is reachable right now.
    measured: list[frozenset[int]] = []
    checked = False

    for path in paths:
        try:
            with open(path, "rb") as fh:
                data = fh.read(CONFIG.max_input_size)
        except OSError:
            continue
        key = cache_key(data)
        if key in cache:
            edges = frozenset(cache[key])
        else:
            edges, _failed = run_showmap(path)
            cache[key] = sorted(edges)
            dirty = True
            if not checked:
                measured.append(edges)
                # Checked once, as early as possible: this is the difference
                # between losing ten seconds and losing the cycle.
                assert_signal(measured)
                checked = len(measured) >= SIGNAL_SAMPLE
        yield path, data, edges

    if dirty:
        save_cache(cache)


def _gcov_layer(snap: CoverageSnapshot):
    """Function/line coverage from the gcov build, for every seed."""
    from ..analysis.gcov import analyze_source_coverage
    from .target import gcov_argv

    def build_cmd(input_path: str) -> list[str]:
        argv, _feed_stdin = gcov_argv(input_path)
        return argv

    return analyze_source_coverage(
        [(s.name, s.data) for s in snap.seeds], build_cmd
    )
