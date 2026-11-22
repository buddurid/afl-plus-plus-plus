"""Run the whole suite: `python -m agent.tests`.

These are self-contained scripts with a `main() -> int`, not pytest cases —
they shell out to real binaries (afl-showmap, a gcov build) and mock only the
LLM. This runner just executes them in order and reports which failed.

    python -m agent.tests             # everything
    python -m agent.tests layering    # one suite by name
"""

from __future__ import annotations

import importlib
import sys
import time

SUITES = [
    "layering",   # static: no target execution, fastest signal
    "smoke",      # mapper/generator/validator against the real test-instr
    "agentic",    # ReAct loop with a mocked LLM
    "langgraph",  # the LangGraph path
    "sdk",        # the Claude Agent SDK path (provider, specs, deadline hook)
    "gcov",       # function/line coverage layer
]


def run(name: str) -> tuple[str, bool, float]:
    module = importlib.import_module(f"agent.tests.{name}_test")
    start = time.time()
    try:
        rc = module.main()
    except SystemExit as e:
        rc = e.code or 0
    except Exception as e:  # noqa: BLE001 - report, don't abort the run
        print(f"  !! {type(e).__name__}: {e}")
        rc = 1
    return name, rc == 0, time.time() - start


def main() -> int:
    wanted = sys.argv[1:] or SUITES
    unknown = [n for n in wanted if n not in SUITES]
    if unknown:
        print(f"unknown suite(s): {', '.join(unknown)}")
        print(f"available: {', '.join(SUITES)}")
        return 2

    results = []
    for name in wanted:
        print(f"\n{'=' * 70}\n== {name}\n{'=' * 70}")
        results.append(run(name))

    print(f"\n{'=' * 70}\nSUMMARY")
    for name, ok, elapsed in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {name:<12} {elapsed:6.1f}s")

    failed = [n for n, ok, _ in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
