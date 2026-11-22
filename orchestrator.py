"""Entry point shim: `python -m agent.orchestrator`.

The implementation lives in `agent.cli.main`. This module exists so the
command line documented in the campaign driver and the README keeps working
after the package split.
"""

from .cli.main import main

if __name__ == "__main__":
    main()
