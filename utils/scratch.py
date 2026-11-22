"""Where transient work directories are created.

Coverage replays and candidate batches need a scratch directory. Which one is
a deployment detail, not a property of the agent, so it is configurable via
FUZZ_SCRATCH_DIR. When unset we fall back to /tmp/opencode if it exists (the
convention this project's campaign runs use) and otherwise let tempfile pick
the system default.
"""

from __future__ import annotations

import os
import tempfile

from ..config import CONFIG

_LEGACY_DEFAULT = "/tmp/opencode"


def scratch_root() -> str | None:
    """Parent directory for temporary work dirs, or None for the OS default."""
    if CONFIG.scratch_dir:
        os.makedirs(CONFIG.scratch_dir, exist_ok=True)
        return CONFIG.scratch_dir
    return _LEGACY_DEFAULT if os.path.isdir(_LEGACY_DEFAULT) else None


def make_scratch_dir(prefix: str) -> str:
    """Create and return a fresh temporary directory under `scratch_root()`."""
    return tempfile.mkdtemp(prefix=prefix, dir=scratch_root())
