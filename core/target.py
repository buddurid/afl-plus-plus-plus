"""How an input is handed to the target process.

A fuzz target takes its input in one of several ways, and the command template
(FUZZ_TARGET_CMD) says which by the placeholder it uses:

    "./target @@"        argv: the placeholder is replaced by the input path
    "./target -f @@"     the target OPENS the path itself; the "-f" flag must
                         be preserved and nothing is piped to stdin
    "./target @-"        the path is passed as argv but stdin stays open
    "./target"           no placeholder: the input is piped to stdin

This logic used to be copy-pasted into the showmap runner, the gcov runner and
the validator's function attribution, with small differences between copies.
It lives here once; `build_argv` is the only place that interprets the
template.
"""

from __future__ import annotations

import os

from ..config import CONFIG


def build_argv(template: str, input_path: str) -> tuple[list[str], bool]:
    """Resolve `template` for one input.

    Returns (argv, feed_stdin) where `feed_stdin` is True when the caller must
    pipe the input file to the process's standard input because the template
    names no way to pass the path.

    The path is made absolute first. Runners execute the target with cwd set
    to FUZZ_TARGET_DIR, so a relative path silently resolves against the wrong
    directory: the target then fails to open every input and reports the exact
    same minimal coverage for all of them. Nothing errors, nothing is ever
    accepted, and the cause is invisible in the numbers.
    """
    input_path = os.path.abspath(input_path)
    base = template.split()

    if "@@" in base:
        i = base.index("@@")
        # "-f @@": the target opens the file itself. Keep the flag.
        if i > 0 and base[i - 1] == "-f":
            return base[: i - 1] + ["-f", input_path] + base[i + 1 :], False
        return base[:i] + [input_path] + base[i + 1 :], False

    if "@-" in base:
        i = base.index("@-")
        return base[:i] + [input_path] + base[i + 1 :], False

    # No placeholder. A bare "-f" already in the template means the target is
    # being pointed at a fixed file, so stdin stays closed.
    return base, "-f" not in base


def target_argv(input_path: str) -> tuple[list[str], bool]:
    """`build_argv` for the configured target command."""
    return build_argv(CONFIG.target_cmd, input_path)


def gcov_argv(input_path: str) -> tuple[list[str], bool]:
    """`build_argv` for the gcov build, falling back to the target command."""
    return build_argv(CONFIG.gcov_target_cmd or CONFIG.target_cmd, input_path)
