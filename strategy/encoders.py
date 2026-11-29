"""Turning a model's description of an input into the bytes the harness wants.

Asking a model for base64 is the worst of both worlds. It has to perform the
encoding itself — arithmetic it is bad at and spends enormous hidden reasoning
on — and the result still says nothing about whether the FRAMING is right. An
input that decodes perfectly but misses the harness's length prefixes or
delimiters never reaches the parser at all.

So the model describes the input semantically (a document, a header value, a
list of strings) and an encoder assembles the bytes. Which encoder to use is
config (`FUZZ_INPUT_ENCODER`), exactly like the header layout is, so the agent
stays target-agnostic while still producing correctly framed inputs.

Adding a target with unusual framing means adding an encoder here and naming
it in that target's .env — not touching the generator.
"""

from __future__ import annotations

from typing import Callable

from ..config import CONFIG


class EncodeError(ValueError):
    pass


# --------------------------------------------------------------------------- #
# Field helpers
# --------------------------------------------------------------------------- #


def _payload_bytes(spec: dict) -> bytes:
    """The raw payload a spec carries, in whichever form it used."""
    text = spec.get("text")
    if isinstance(text, str) and text:
        return text.encode("utf-8", errors="replace")

    hexstr = spec.get("hex")
    if isinstance(hexstr, str) and hexstr.strip():
        cleaned = "".join(hexstr.split()).removeprefix("0x")
        if len(cleaned) % 2:
            cleaned = cleaned[:-1]
        try:
            return bytes.fromhex(cleaned)
        except ValueError:
            pass

    b64 = spec.get("data_base64")
    if isinstance(b64, str) and b64.strip():
        from .generation import _b64_decode_tolerant

        return _b64_decode_tolerant("".join(b64.split()))

    return b""


# --------------------------------------------------------------------------- #
# Encoders
# --------------------------------------------------------------------------- #


def encode_raw(spec: dict) -> bytes:
    """The payload, verbatim. For harnesses that take the file as-is."""
    return _payload_bytes(spec)


_INT_FORMS = {
    "u8": (1, "big"), "u16be": (2, "big"), "u16le": (2, "little"),
    "u32be": (4, "big"), "u32le": (4, "little"),
    "u64be": (8, "big"), "u64le": (8, "little"),
}


def _part_bytes(part) -> bytes:
    """One segment of a `parts` list.

    A segment is either a payload ({"text"} / {"hex"}) or a single integer
    written at a stated width and byte order ({"u32be": 4}). That is enough
    to express any fixed framing a harness imposes -- length prefixes,
    option words, magic numbers -- without this module, or anyone's config,
    knowing which harness is in front of it.
    """
    if isinstance(part, (str, bytes)):
        return part.encode("utf-8", errors="replace") if isinstance(part, str) else part
    if not isinstance(part, dict):
        return b""
    for form, (width, endian) in _INT_FORMS.items():
        if form in part:
            try:
                value = int(part[form]) & ((1 << (8 * width)) - 1)
            except (TypeError, ValueError):
                raise EncodeError(f"{form} needs an integer, got {part[form]!r}")
            return value.to_bytes(width, endian)
    return _payload_bytes(part)


def encode_parts(spec: dict) -> bytes:
    """Concatenate the segments of a `parts` list, in order."""
    parts = spec.get("parts")
    if not isinstance(parts, (list, tuple)):
        return b""
    out = bytearray()
    for part in parts:
        out += _part_bytes(part)
    return bytes(out)


#: There is no configured encoder. Which one applies is decided by the shape
#: of the spec the model emitted, because the model is the thing that read
#: the harness and knows what bytes it wants.
ENCODERS: dict[str, Callable[[dict], bytes]] = {
    "parts": encode_parts,
    "raw": encode_raw,
}


def encoder_for(spec: dict) -> str:
    return "parts" if isinstance(spec.get("parts"), (list, tuple)) else "raw"


# --------------------------------------------------------------------------- #
# What the model is told to produce
# --------------------------------------------------------------------------- #

SCHEMA_HINT = (
    'Give each input either as "text" (when the harness takes the bytes as '
    'they are and they are textual) or "hex" (lowercase hex, no separators) '
    'for binary. When the harness carves a fixed header out of the input '
    'first, give "parts": an ordered list where each element is {"text": ...} '
    ', {"hex": ...} or one integer field written as {"u32be": N} (also u8, '
    'u16be/le, u32le, u64be/le). Work the framing out from the harness '
    'source; nothing is added for you. Do NOT use base64.'
)


def schema_hint() -> str:
    """The instruction fragment describing the fields the model must emit."""
    return SCHEMA_HINT


def encode_candidate(spec: dict, max_size: int | None = None) -> bytes | None:
    """Assemble one candidate's bytes, or None when nothing usable was given."""
    if not isinstance(spec, dict):
        return None
    try:
        raw = ENCODERS[encoder_for(spec)](spec)
    except EncodeError:
        raise
    except Exception:  # noqa: BLE001 - a malformed spec is not fatal
        return None

    if not raw:
        return None
    limit = max_size or CONFIG.max_input_size
    return raw[:limit] or None
