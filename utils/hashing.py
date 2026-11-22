"""Content hashing used for dedup and cache keys."""

from __future__ import annotations

import hashlib


def sha256_hex(data: bytes) -> str:
    """Full hex digest — the key for the showmap result cache."""
    return hashlib.sha256(data).hexdigest()


def short_digest(data: bytes, length: int = 16) -> str:
    """Truncated digest for human-facing names and dedup sets."""
    return hashlib.sha256(data).hexdigest()[:length]
