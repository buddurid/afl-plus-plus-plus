"""The cycle context, reachable from outside the cycle.

A running cycle accumulates state (accepted inputs, new edges, candidate
counts) in a plain dict. When the driver's hard timeout fires, the SIGTERM
handler in the CLI has to report whatever that cycle had achieved so far —
but the handler runs far away from the loop that owns the dict.

Previously each execution path reached into the orchestrator module and set an
attribute on it (`orchestrator._cycle_ctx = ctx`), which the handler then read
back out of its own globals. That worked, but it was an undeclared contract
between three modules and it only avoided a circular import by hiding the
import inside a function.

This module makes the hand-off explicit: the loop publishes, the handler
reads, and neither imports the other.
"""

from __future__ import annotations

from typing import Any

_cycle_ctx: dict[str, Any] | None = None


def set_cycle_context(ctx: dict[str, Any]) -> None:
    """Publish the context of the cycle that is starting."""
    global _cycle_ctx
    _cycle_ctx = ctx


def current_cycle_context() -> dict[str, Any]:
    """The running cycle's context, or an empty dict if none is active."""
    return _cycle_ctx or {}


def clear_cycle_context() -> None:
    global _cycle_ctx
    _cycle_ctx = None
