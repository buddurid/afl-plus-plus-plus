"""Finding the input files that make up the corpus.

Two sources feed a coverage snapshot:

  * the agent's own working corpus (`FUZZ_CORPUS_DIR`), and
  * the LIVE queue of the running campaign (`FUZZ_LIVE_QUEUE_DIRS`).

Including the live queue is what makes "accepted" mean *adds an edge the whole
campaign does not already have*, rather than merely beating a static seed set
— without it the agent would happily re-discover inputs AFL already has and
they would be dropped by AFL's own import dedup.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from ..config import CONFIG
from ..utils.hashing import short_digest

# AFL++ bookkeeping that is not an input.
SKIP_NAMES = {
    "fuzzer_stats", "plot_data", "auto_dict.txt", "state",
    ".cur_input", "README", "README.txt", ".gitkeep", ".gitignore",
}
SKIP_DIRS = {".state", ".git", "crashes", "hangs", ".svn"}
SKIP_SUFFIXES = (".log", ".txt", ".md", ".options", ".dict")

# How many leading bytes identify an input for dedup purposes.
_DEDUP_PREFIX = 4096


@dataclass
class Seed:
    """One corpus input and the edges it covers."""

    path: str
    data: bytes
    edges: frozenset[int] = field(default_factory=frozenset)

    @property
    def name(self) -> str:
        return os.path.basename(self.path)

    @property
    def digest(self) -> str:
        return short_digest(self.data)


def load_corpus(corpus_dir: str | None = None) -> list[str]:
    """Collect candidate input files from a corpus directory.

    Robust to real-world layouts: a plain directory of files, AFL++ sync dirs
    (default/queue/, */queue/), or nested project subdirs such as those
    produced by scripts/ossfuzz_pull.py. Skips empty files and AFL++ metadata,
    and deduplicates by content prefix so per-seed showmap work isn't wasted.
    """
    directory = corpus_dir or CONFIG.corpus_dir
    if not os.path.isdir(directory):
        return []

    out: list[str] = []
    seen: set[bytes] = set()
    for root, dirs, files in os.walk(directory):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")]
        for name in sorted(files):
            if name in SKIP_NAMES or name.endswith(SKIP_SUFFIXES):
                continue
            path = os.path.join(root, name)
            blob = _dedup_key(path)
            if blob is None or blob in seen:
                continue
            seen.add(blob)
            out.append(path)
    return out


def load_live_queue(seen: set[bytes] | None = None) -> list[str]:
    """Newest inputs of the live AFL campaign queue(s).

    `seen` carries the dedup set from the base corpus so an input present in
    both is only counted once. Returns at most CONFIG.live_queue_max paths,
    newest first.
    """
    spec = CONFIG.live_queue_dirs
    if not spec:
        return []
    seen = seen if seen is not None else set()

    roots = [raw.strip() for raw in spec.replace(",", ":").split(":") if raw.strip()]

    files: list[tuple[float, str]] = []
    for root in roots:
        if not os.path.isdir(root):
            continue
        for name in os.listdir(root):
            path = os.path.join(root, name)
            try:
                if not os.path.isfile(path) or os.path.getsize(path) == 0:
                    continue
                files.append((os.path.getmtime(path), path))
            except OSError:
                continue
    files.sort(reverse=True)  # newest first

    out: list[str] = []
    for _mtime, path in files:
        if len(out) >= CONFIG.live_queue_max:
            break
        blob = _dedup_key(path)
        if blob is None or blob in seen:
            continue
        seen.add(blob)
        out.append(path)
    return out


def _dedup_key(path: str) -> bytes | None:
    """Leading bytes of a non-empty file, or None if unreadable/empty."""
    try:
        if os.path.getsize(path) == 0:
            return None
        with open(path, "rb") as fh:
            return fh.read(_DEDUP_PREFIX)
    except OSError:
        return None
