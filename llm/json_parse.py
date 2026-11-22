"""Recovering JSON from whatever a chat model actually emitted.

Models are asked for JSON and reply with prose around it, code fences, pretty
reasoning before the object, unescaped control characters inside strings, or
Python-style string concatenation. Rather than fail the cycle on any of that,
we try progressively more aggressive repairs and take the first that parses.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .errors import LLMError

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
_STRING_CONCAT = re.compile(r'"\s*\+\s*"')


def balanced_slices(text: str) -> list[str]:
    """Return top-level balanced {...} and [...] substrings, in order.

    Tracks string state so braces inside JSON strings do not confuse the depth
    counter. Recovers embedded JSON far more reliably than find/rfind.
    """
    out: list[str] = []
    for opener, closer in (("{", "}"), ("[", "]")):
        depth = 0
        start = -1
        in_str = False
        esc = False
        for i, ch in enumerate(text):
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == opener:
                if depth == 0:
                    start = i
                depth += 1
            elif ch == closer and depth > 0:
                depth -= 1
                if depth == 0 and start != -1:
                    out.append(text[start : i + 1])
    return out


def extract_json(raw: str) -> Any:
    """Parse JSON out of a model response, or raise LLMError."""
    text = raw.strip()

    candidates: list[str] = []
    candidates.extend(m.group(1).strip() for m in _FENCE.finditer(text))
    candidates.append(text)
    candidates.extend(balanced_slices(text))

    seen: set[str] = set()
    for candidate in candidates:
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        # repair Python-style concatenation: "abc" + "def" -> "abcdef"
        repaired = _STRING_CONCAT.sub("", candidate)
        for variant in (candidate, repaired):
            # strict=False tolerates raw control characters inside strings
            for kwargs in ({"strict": False}, {}):
                try:
                    return json.loads(variant, **kwargs)
                except (json.JSONDecodeError, ValueError):
                    continue

    raise LLMError(
        f"Could not parse JSON from LLM response (len={len(raw)}):\n{raw[:800]}")
