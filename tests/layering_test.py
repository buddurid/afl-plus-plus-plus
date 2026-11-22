"""Enforce the package layering described in agent/README.md.

The value of the split is that `core` and `analysis` answer factual questions
about the target without a provider key — you can run them, test them and
trust them offline. That property is easy to lose by accident: one convenience
import of `..llm` inside a coverage helper and the whole bottom of the stack
needs an API key to import.

This test reads the imports statically (no execution), so it catches the
violation at the point it is written.

Run: python -m agent.tests.layering_test
"""

from __future__ import annotations

import ast
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

AGENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Each package may import only from itself and the ones listed here.
ALLOWED: dict[str, set[str]] = {
    "config":   set(),
    "utils":    {"config"},
    "core":     {"config", "utils", "analysis"},
    "analysis": {"config", "utils"},
    "llm":      {"config", "utils"},
    "strategy": {"config", "utils", "core", "analysis", "llm"},
    "loop":     {"config", "utils", "core", "analysis", "llm", "strategy"},
    "cli":      {"config", "utils", "core", "analysis", "llm", "strategy", "loop"},
}

# Packages that must stay runnable without a provider: nothing they import may
# reach the LLM layer, directly or through a sibling.
OFFLINE = {"config", "utils", "core", "analysis"}


def _package_of(path: str) -> str | None:
    """The top-level agent subpackage a file belongs to."""
    rel = os.path.relpath(path, AGENT_DIR)
    parts = rel.split(os.sep)
    return parts[0] if len(parts) > 1 else None


def _imported_packages(path: str, package: str) -> set[str]:
    """Agent subpackages referenced by the relative imports in `path`."""
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=path)

    found: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom):
            continue
        # level 1 = same package ("from .x"), level 2 = sibling ("from ..x")
        if node.level == 2 and node.module:
            found.add(node.module.split(".")[0])
        elif node.level == 1:
            found.add(package)        # self-import, always fine
    return found


def main() -> int:
    violations: list[str] = []
    checked = 0

    for root, dirs, files in os.walk(AGENT_DIR):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for name in files:
            if not name.endswith(".py"):
                continue
            path = os.path.join(root, name)
            package = _package_of(path)
            if package is None or package not in ALLOWED:
                continue  # top-level shim module
            checked += 1

            rel = os.path.relpath(path, AGENT_DIR)
            for imported in _imported_packages(path, package):
                if imported == package:
                    continue
                if imported not in ALLOWED:
                    continue  # not an agent subpackage
                if imported not in ALLOWED[package]:
                    violations.append(
                        f"{rel}: {package}/ may not import {imported}/ "
                        f"(allowed: {sorted(ALLOWED[package]) or 'nothing'})")
                if package in OFFLINE and imported == "llm":
                    violations.append(
                        f"{rel}: {package}/ must stay runnable without a "
                        f"provider, but imports llm/")

    print(f"checked {checked} modules across {len(ALLOWED)} packages")
    if violations:
        print("\nLAYERING VIOLATIONS:")
        for v in sorted(set(violations)):
            print("  -", v)
        return 1

    print("\nLAYERING TEST PASSED — no package imports above its layer")
    return 0


if __name__ == "__main__":
    sys.exit(main())
