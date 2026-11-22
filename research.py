"""Entry point shim: `python -m agent.research`.

The implementation lives in `agent.strategy.research`.
"""

from .strategy.research import (load_research, main, research_brief,
                                run_research)

__all__ = ["main", "run_research", "load_research", "research_brief"]

if __name__ == "__main__":
    main()
