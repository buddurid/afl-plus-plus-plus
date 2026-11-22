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


def header_endian() -> str:
    return "big" if CONFIG.harness_header_endian.strip().lower() == "big" else "little"


def header_layout() -> list[tuple[int, int]]:
    """[(offset, width), ...] from FUZZ_HARNESS_HEADER_FIELDS."""
    spec = CONFIG.harness_header_fields or CONFIG.harness_control_field or ""
    layout: list[tuple[int, int]] = []
    for part in spec.replace(",", " ").split():
        try:
            offset, width = part.split(":", 1)
            layout.append((int(offset), int(width)))
        except ValueError:
            continue
    return layout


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


def encode_header_strings(spec: dict) -> bytes:
    """A fixed-width integer header, then backslash-newline delimited strings.

    This is the shape of OSS-Fuzz's FuzzedDataProvider-style helpers: a few
    control integers, then a sequence of strings where `\\` + newline ends a
    string and `\\\\` escapes a backslash. Everything about it is read from
    config — the field layout, the widths and the byte order — so the encoder
    itself knows nothing about any particular project.

    The model supplies `header` (integers, one per configured field) and
    `strings`; when it supplies `text` instead, that becomes the final string
    and `url` (or a default) the one before it.
    """
    layout = header_layout()
    if not layout:
        raise EncodeError("encoder 'header_strings' needs FUZZ_HARNESS_HEADER_FIELDS")

    values = spec.get("header")
    if not isinstance(values, (list, tuple)):
        values = []

    endian = header_endian()
    size = max(offset + width for offset, width in layout)
    header = bytearray(size)
    for i, (offset, width) in enumerate(layout):
        try:
            value = int(values[i]) if i < len(values) else 0
        except (TypeError, ValueError):
            value = 0
        value &= (1 << (8 * width)) - 1
        header[offset:offset + width] = value.to_bytes(width, endian)

    strings = spec.get("strings")
    if not isinstance(strings, (list, tuple)) or not strings:
        payload = _payload_bytes(spec)
        if not payload:
            return b""
        url = spec.get("url")
        url = url if isinstance(url, str) and url else "doc"
        strings = [url, payload]

    out = bytearray(header)
    for item in strings:
        out += _escape_string(item)
    return bytes(out)


def _escape_string(item) -> bytes:
    r"""Escape one string for the backslash-newline framing.

    A literal backslash doubles; the string is terminated by `\` + `\n`.
    Mirrors the reader exactly: it ends a string only on `\` immediately
    followed by a newline.
    """
    if isinstance(item, bytes):
        raw = item
    else:
        raw = str(item).encode("utf-8", errors="replace")
    return raw.replace(b"\\", b"\\\\") + b"\\\n"


ENCODERS: dict[str, Callable[[dict], bytes]] = {
    "raw": encode_raw,
    "header_strings": encode_header_strings,
}


# --------------------------------------------------------------------------- #
# What the model is told to produce
# --------------------------------------------------------------------------- #

SCHEMA_HINTS = {
    "raw": (
        'Give each input as "text" (the input as text) when the format is '
        'textual, or "hex" (lowercase hex bytes, no separators) when it is '
        "binary. Do NOT use base64."
    ),
    "header_strings": (
        'Give each input as:\n'
        '  "header":  array of integers, one per header field, in order\n'
        '  "strings": array of strings written after the header, in order\n'
        'The framing (field widths, byte order, delimiters) is applied for '
        'you — supply the VALUES, not the encoded bytes. Do NOT use base64.'
    ),
}


def encoder_name() -> str:
    name = (CONFIG.input_encoder or "raw").strip()
    return name if name in ENCODERS else "raw"


def schema_hint() -> str:
    """The instruction fragment describing the fields the model must emit."""
    return SCHEMA_HINTS.get(encoder_name(), SCHEMA_HINTS["raw"])


def encode_candidate(spec: dict, max_size: int | None = None) -> bytes | None:
    """Assemble one candidate's bytes, or None when nothing usable was given."""
    if not isinstance(spec, dict):
        return None
    try:
        raw = ENCODERS[encoder_name()](spec)
    except EncodeError:
        raise
    except Exception:  # noqa: BLE001 - a malformed spec is not fatal
        return None

    if not raw:
        return None
    limit = max_size or CONFIG.max_input_size
    return raw[:limit] or None
