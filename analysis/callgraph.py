"""Static call graph of the target, rooted at the harness entry point.

Coverage says WHICH code never ran. It does not say whether that code can be
reached from this harness at all, or what would have to happen for it to run.
Those are the questions that decide whether a target is worth an attempt, and
they are answered by the call graph:

  * reachable      is there any call path from the harness entry to it?
                   Grouping by file (the previous proxy) called 1267 libxml2
                   functions "dark but reachable"; following the graph from
                   the entry point gives ~100. The rest belong to subsystems
                   this harness never calls, and no input can change that.

  * the path       entry -> ... -> target is the FLOW that has to happen, and
                   each edge on it is a place where a condition may block.

  * the frontier   the first edge on that path where coverage stops. The
                   caller ran, the callee never did, so the gate is inside
                   that one caller -- a single function to read instead of a
                   subsystem to guess about.

Parsing is regex-based over C sources rather than clang-based: it costs ~1s
for libxml2's 4.8MB and needs no build, no compile database and no container.
The tradeoffs are in `KNOWN_LIMITS` and are reported to the agent, because a
reachability claim that quietly omits function pointers is worse than none.

Nothing here is target-specific: the source directory, the harness file and
the entry symbol all come from config.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from ..config import CONFIG

KNOWN_LIMITS = (
    "direct calls only: paths taken through function pointers (SAX-style "
    "dispatch tables, callbacks) are MISSING, so a target may be reachable "
    "in ways this graph cannot show; and static reachability "
    "OVER-approximates, since the harness may disable a feature or mask an "
    "option bit that gates the path at run time"
)

_DEF_RE = re.compile(r"^([A-Za-z_]\w*)\s*\(", re.M)
_CALL_RE = re.compile(r"\b([A-Za-z_]\w*)\s*\(")

# C keywords and common type names that look like calls at a glance.
_NOT_CALLS = {
    "if", "for", "while", "switch", "return", "sizeof", "do", "else", "case",
    "break", "continue", "goto", "default", "typedef", "struct", "union",
    "enum", "static", "const", "void", "int", "char", "long", "short",
    "unsigned", "signed", "float", "double", "extern", "inline", "register",
    "volatile", "_Bool", "va_start", "va_end", "va_arg", "offsetof",
}


@dataclass
class CallGraph:
    entry: str = ""
    # function -> list of called functions, in source order
    edges: dict[str, list[str]] = field(default_factory=dict)
    # function -> (file, line)
    where: dict[str, tuple[str, int]] = field(default_factory=dict)
    skipped_files: list[str] = field(default_factory=list)

    # ---------------------------------------------------------------- #

    def reachable(self, root: str | None = None) -> set[str]:
        """Every function reachable from `root` (default: the entry point)."""
        root = root or self.entry
        seen: set[str] = set()
        stack = [root]
        while stack:
            for callee in self.edges.get(stack.pop(), []):
                if callee not in seen:
                    seen.add(callee)
                    stack.append(callee)
        return seen

    def depths(self, root: str | None = None) -> dict[str, int]:
        """Shortest call depth from `root` to each reachable function."""
        from collections import deque

        root = root or self.entry
        dist = {root: 0}
        queue = deque([root])
        while queue:
            node = queue.popleft()
            for callee in self.edges.get(node, []):
                if callee not in dist:
                    dist[callee] = dist[node] + 1
                    queue.append(callee)
        return dist

    def path_to(self, target: str, root: str | None = None) -> list[str]:
        """Shortest call path root -> target, or [] when there is none."""
        from collections import deque

        root = root or self.entry
        if target == root:
            return [root]
        prev: dict[str, str] = {root: ""}
        queue = deque([root])
        while queue:
            node = queue.popleft()
            for callee in self.edges.get(node, []):
                if callee in prev:
                    continue
                prev[callee] = node
                if callee == target:
                    path = [callee]
                    while prev[path[-1]]:
                        path.append(prev[path[-1]])
                    return list(reversed(path))
                queue.append(callee)
        return []

    def callers_of(self, target: str) -> list[str]:
        """Functions that call `target` directly."""
        return sorted(name for name, callees in self.edges.items()
                      if target in callees)


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #


def _function_bodies(text: str, filename: str) -> dict[str, tuple[int, str]]:
    """name -> (line, body) for every function DEFINED in `text`.

    Matches the common C layout where the function name starts a line, with
    the return type on the line before. A declaration is rejected by requiring
    `{` before `;` after the parameter list.
    """
    out: dict[str, tuple[int, str]] = {}
    for match in _DEF_RE.finditer(text):
        name = match.group(1)
        if name in _NOT_CALLS:
            continue
        rest = text[match.end():]
        close = rest.find(")")
        if close < 0:
            continue
        tail = rest[close + 1:close + 400]
        brace, semi = tail.find("{"), tail.find(";")
        if brace < 0 or (0 <= semi < brace):
            continue  # a prototype, not a definition
        start = match.end() + close + 1 + brace
        depth, i = 0, start
        while i < len(text):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        out[name] = (text[:match.start()].count("\n") + 1, text[start:i])
    return out


def _source_files(source_dir: Path, harness: Path, entry: str) -> tuple[list[Path], list[str]]:
    """Every C source to parse, minus sibling harnesses.

    A fuzz project usually ships MANY targets, each defining the same entry
    symbol (libxml2 has 14). Parsing them all collapses every entry point into
    one node and invents call edges -- the first version of this reported that
    the xml harness calls XPath, which it does not. Any file other than the
    configured harness that defines the entry symbol is therefore skipped.
    """
    files: list[Path] = []
    skipped: list[str] = []
    harness = harness.resolve() if harness else None
    for path in sorted(source_dir.rglob("*.c")):
        if harness and path.resolve() == harness:
            files.append(path)
            continue
        try:
            head = path.read_text(errors="replace")
        except OSError:
            continue
        if re.search(rf"^{re.escape(entry)}\s*\(", head, re.M):
            skipped.append(path.name)
            continue
        files.append(path)
    if harness and harness.is_file() and harness not in files:
        files.append(harness)
    return files, skipped


def build(source_dir: str | None = None, harness_file: str | None = None,
          entry: str | None = None) -> CallGraph | None:
    """Parse the target's sources into a call graph. None when unconfigured."""
    source_dir = source_dir or CONFIG.source_dir
    if not source_dir or not Path(source_dir).is_dir():
        return None
    entry = entry or CONFIG.harness_entry
    harness = Path(harness_file or CONFIG.harness_file or "")

    files, skipped = _source_files(Path(source_dir), harness, entry)

    bodies: dict[str, tuple[int, str]] = {}
    where: dict[str, tuple[str, int]] = {}
    for path in files:
        try:
            text = path.read_text(errors="replace")
        except OSError:
            continue
        for name, (line, body) in _function_bodies(text, path.name).items():
            bodies[name] = (line, body)
            where[name] = (path.name, line)

    edges: dict[str, list[str]] = {}
    for name, (_line, body) in bodies.items():
        callees: list[str] = []
        for match in _CALL_RE.finditer(body):
            callee = match.group(1)
            if callee != name and callee in bodies and callee not in callees:
                callees.append(callee)
        edges[name] = callees

    return CallGraph(entry=entry, edges=edges, where=where, skipped_files=skipped)


# --------------------------------------------------------------------------- #
# Joining the graph with coverage
# --------------------------------------------------------------------------- #


def frontier_edge(path: list[str], is_covered) -> tuple[str, str] | None:
    """The first (caller, callee) on `path` where coverage stops.

    This is the blocker. Everything before it runs; the callee never does, so
    whatever prevents the call is inside that single caller -- one function to
    read, rather than a subsystem to reason about.
    """
    for caller, callee in zip(path, path[1:]):
        if is_covered(caller) and not is_covered(callee):
            return caller, callee
    return None


def describe_path(path: list[str], graph: CallGraph, is_covered) -> list[dict]:
    """Each hop on a path with its coverage state, for the agent to read."""
    out = []
    for name in path:
        file_, line = graph.where.get(name, ("?", 0))
        out.append({"function": name, "file": file_, "line": line,
                    "covered": bool(is_covered(name))})
    return out
