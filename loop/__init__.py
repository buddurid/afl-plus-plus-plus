"""The cycle: deciding what to do, doing it, and remembering the result.

Two interchangeable execution paths share everything that matters:

    react.py   a dependency-free ReAct loop
    graph.py   the same thing as a LangGraph state machine (the path the
               campaign driver uses, for its checkpointing)

Both are driven by the prompt and brief in `brief.py`, act through the tools
in `tools.py` (declared to the model by `schemas.py`), and record what
happened in `memory.py`.
"""

from .memory import Memory
from .schemas import TOOL_SCHEMAS
from .tools import TOOL_IMPLS

__all__ = ["Memory", "TOOL_SCHEMAS", "TOOL_IMPLS"]
