"""Errors raised by the LLM layer."""

from __future__ import annotations


class LLMError(RuntimeError):
    """A provider call failed, returned nothing, or returned unparsable JSON.

    Deliberately broad: the agent treats every provider failure the same way
    (try another model, then try again later), so callers rarely need to
    distinguish them.
    """
