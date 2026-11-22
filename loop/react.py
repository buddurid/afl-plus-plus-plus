"""Hand-rolled ReAct loop: the LLM picks the next tool, we run it.

The alternative execution path to `graph.py` (LangGraph). Both share the same
system prompt, brief, tool implementations and memory; this one has no
external dependency, which makes it the easier of the two to test and debug.

Guardrails are deterministic: the step budget is capped and `finalize_cycle`
is forced if the agent never calls it, so memory is always updated.
"""

from __future__ import annotations

import json
import time
from typing import Any

from ..config import CONFIG
from ..core import analyze
from .brief import AGENT_SYSTEM, build_brief
from .context import set_cycle_context
from .memory import Memory
from .schemas import TOOL_SCHEMAS
from .tools import TOOL_IMPLS


class AgentError(RuntimeError):
    pass


def run_agentic_cycle(llm, mem: Memory) -> dict:
    """One full agent-driven cycle. Returns a report dict."""
    CONFIG.ensure_dirs()

    # Ground-truth snapshot for the brief (cheap: also warms up ctx lazily)
    snapshot = analyze()
    ctx: dict[str, Any] = {"memory": mem, "mode": "agentic"}
    set_cycle_context(ctx)

    messages: list[dict] = [
        {"role": "system", "content": AGENT_SYSTEM},
        {"role": "user", "content": build_brief(mem, snapshot)},
    ]

    tool_trace: list[dict] = []
    finalized = False
    steps = 0
    t0 = time.time()

    while steps < CONFIG.agent_max_steps:
        steps += 1
        resp = llm.raw_chat(messages, tools=TOOL_SCHEMAS)
        msg = resp.choices[0].message

        # No tool call => agent wants to talk; nudge it to act or finalize.
        if not msg.tool_calls:
            messages.append({"role": "assistant", "content": msg.content or ""})
            messages.append({
                "role": "user",
                "content": (
                    "Respond only by calling tools. If you are done, call "
                    "finalize_cycle with your summary."
                ),
            })
            continue

        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                tc.model_dump() if hasattr(tc, "model_dump") else tc
                for tc in msg.tool_calls
            ],
        })

        for tc in msg.tool_calls:
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}

            impl = TOOL_IMPLS.get(name)
            if impl is None:
                observation = {"error": f"unknown tool {name}"}
            else:
                if name == "generate_inputs":
                    ctx["generated_total"] = ctx.get("generated_total", 0) + CONFIG.gen_batch_size
                try:
                    observation = impl(llm, ctx, **args)
                except Exception as e:  # tool failure must not kill the cycle
                    observation = {"error": f"{type(e).__name__}: {e}"}

            if name == "finalize_cycle":
                finalized = True

            tool_trace.append({"step": steps, "tool": name, "args": args})
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": json.dumps(observation, default=str)[:8000],
            })

        if finalized:
            break

    if not finalized:
        # Guardrail: force-finalize so memory is always updated.
        try:
            TOOL_IMPLS["finalize_cycle"](llm, ctx,
                                         summary="(forced) agent hit step budget")
        except Exception:
            pass
        forced = True
    else:
        forced = False

    return {
        "mode": "agentic",
        "steps": steps,
        "forced_finalize": forced,
        "tool_trace": tool_trace,
        "accepted": ctx.get("accepted_this_cycle", 0),
        "new_edges": ctx.get("new_edges_this_cycle", 0),
        "candidates": ctx.get("generated_total", 0),
        "duration_sec": round(time.time() - t0, 1),
    }
