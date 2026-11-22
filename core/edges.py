"""Edge coverage of a single input, via afl-showmap.

This is the agent's ground truth for "did this input add coverage". Results
are cached on disk keyed by the input's content hash, so repeated snapshots
over a mostly-stable corpus don't re-execute the target thousands of times.
"""

from __future__ import annotations

import json
import os
import subprocess

from ..config import CONFIG
from ..utils.hashing import sha256_hex
from .target import target_argv

# Entries kept in the on-disk showmap cache before it is pruned.
_CACHE_LIMIT = 5000


def run_showmap(input_path: str) -> tuple[frozenset[int], bool]:
    """Run afl-showmap on one input.

    Returns (edges, failed) where `failed` means the target crashed, hung or
    exited non-zero. Edges are kept even on failure: a crashing input still
    executed code on its way down.
    """
    argv, feed_stdin = target_argv(input_path)
    cmd = [
        CONFIG.showmap_bin,
        "-q",                                    # quiet
        "-t", str(CONFIG.exec_timeout * 1000),
        "-o", "-",                               # write the map to stdout
        "--",
    ] + argv

    stdin_file = None
    if feed_stdin:
        try:
            stdin_file = open(input_path, "rb")
        except OSError:
            stdin_file = None

    env = dict(os.environ, AFL_QUIET="1", AFL_SKIP_CPUFREQ="1")
    try:
        proc = subprocess.run(
            cmd,
            cwd=CONFIG.target_dir,
            env=env,
            stdin=stdin_file,
            capture_output=True,
            timeout=CONFIG.exec_timeout + 5,
        )
    except subprocess.TimeoutExpired:
        return frozenset(), True
    finally:
        if stdin_file:
            stdin_file.close()

    return _parse_showmap(proc.stdout), proc.returncode != 0


def _parse_showmap(stdout: bytes) -> frozenset[int]:
    """Parse showmap's "edge_id:hit_count" lines into an edge set."""
    edges: set[int] = set()
    for line in stdout.decode(errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            edges.add(int(line.split(":")[0].split("@")[0]))
        except ValueError:
            continue
    return frozenset(edges)


# --------------------------------------------------------------------------- #
# Disk cache
# --------------------------------------------------------------------------- #


def _cache_path() -> str:
    """Cache file, kept beside the memory file so runs don't cross-contaminate."""
    return CONFIG.memory_path + ".showmap_cache.json"


def load_cache() -> dict[str, list[int]]:
    try:
        with open(_cache_path(), encoding="utf-8") as fh:
            raw = json.load(fh)
        return raw if isinstance(raw, dict) else {}
    except (OSError, ValueError):
        return {}


def save_cache(cache: dict[str, list[int]]) -> None:
    if len(cache) > _CACHE_LIMIT:
        # dicts preserve insertion order, so this keeps a stable subset
        keep = sorted(cache.keys())[:_CACHE_LIMIT]
        cache = {k: cache[k] for k in keep}
    try:
        with open(_cache_path(), "w", encoding="utf-8") as fh:
            json.dump(cache, fh)
    except OSError:
        pass


def cache_key(data: bytes) -> str:
    return sha256_hex(data)
