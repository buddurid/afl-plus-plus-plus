"""Entry point shim: `python -m agent.minimize`.

The implementation lives in `agent.core.minimize`.
"""

from .core.minimize import MinimizeError, available, main, minimize_corpus

__all__ = ["main", "minimize_corpus", "available", "MinimizeError"]

if __name__ == "__main__":
    main()
