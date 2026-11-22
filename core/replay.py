"""Immediate function-level coverage of arbitrary inputs.

`validate.py` answers "did this input add an edge the campaign doesn't have?".
That is necessary but not sufficient for a DIRECTED hunt: the LLM was asked to
reach a SPECIFIC unreached function, so we must check whether that function
executed — right now, before injecting anything.

This module runs the clang-coverage build (a libFuzzer binary instrumented
with llvm source-based coverage) over a set of candidate files and returns the
set of function names that executed:

  1. run `/out/<fuzzer> <cand1> <cand2> ...` with LLVM_PROFILE_FILE set, which
     executes each input once and writes a single .profraw;
  2. merge with llvm-profdata and export with llvm-cov, inside the container
     (the host LLVM is usually too old for the profraw format);
  3. parse the export and return the covered function names.

Config-driven (FUZZ_COVERAGE_*), so it is target-agnostic.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from ..config import CONFIG
from ..utils import docker
from ..utils.scratch import make_scratch_dir


class CoverageReplayError(RuntimeError):
    pass


def available() -> bool:
    """True when function-level replay is configured and the binary exists."""
    if not CONFIG.coverage_dir or not CONFIG.coverage_bin:
        return False
    try:
        return (Path(CONFIG.coverage_dir) / CONFIG.coverage_bin).is_file()
    except OSError:
        return False


def _binary_path() -> Path:
    if not CONFIG.coverage_dir:
        raise CoverageReplayError(
            "FUZZ_COVERAGE_DIR is not set — function-level replay unavailable")
    binary = Path(CONFIG.coverage_dir) / CONFIG.coverage_bin
    if not binary.is_file():
        raise CoverageReplayError(f"coverage binary not found: {binary}")
    return binary


def run_coverage(input_paths: list[str]) -> set[str]:
    """Run the coverage build on `input_paths`; return covered function names.

    All inputs execute in ONE process, so the profraw holds their union.
    Raises CoverageReplayError on failure.
    """
    return _run_coverage(input_paths, detail=False)


def _run_coverage(input_paths: list[str], detail: bool = False):
    """Shared replay. With `detail`, also return per-file covered lines."""
    if not input_paths:
        return (set(), {}) if detail else set()
    _binary_path()

    cov_dir = Path(CONFIG.coverage_dir).resolve()
    bin_name = CONFIG.coverage_bin
    image = CONFIG.coverage_image or "gcr.io/oss-fuzz-base/base-runner"
    work = Path(make_scratch_dir("covr_"))

    try:
        staged = _stage_inputs(input_paths, work)
        if not staged:
            return (set(), {}) if detail else set()
        (work / "run.profraw").unlink(missing_ok=True)

        volumes = {str(cov_dir): "/out", str(work): "/work"}

        # 1) execute every input once, capturing a single profraw
        proc = docker.run(
            image,
            ["bash", "-c", f"cd /out && /out/{bin_name} " + " ".join(staged)],
            volumes=volumes,
            env={"LLVM_PROFILE_FILE": "/work/run.profraw",
                 "ASAN_OPTIONS": "detect_leaks=0:symbolize=0"},
            timeout=CONFIG.coverage_timeout,
        )
        # libFuzzer exits non-zero even on success; the profraw is the signal.
        if not (work / "run.profraw").is_file():
            raise CoverageReplayError(
                "coverage run produced no profraw: "
                + (proc.stderr or proc.stdout or "")[-300:])

        # 2) merge + export, inside the container
        proc = docker.run(image, ["bash", "-c", _export_script(bin_name)],
                          volumes=volumes, timeout=CONFIG.coverage_timeout)
        export_path = work / "export.json"
        if not export_path.is_file() or export_path.stat().st_size == 0:
            raise CoverageReplayError(
                "coverage export failed: "
                + (proc.stderr or proc.stdout or "")[-300:])

        if detail:
            return _covered_functions(export_path), covered_lines(export_path)
        return _covered_functions(export_path)
    except subprocess.TimeoutExpired as e:
        raise CoverageReplayError(
            f"coverage replay timed out after {CONFIG.coverage_timeout}s") from e
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _stage_inputs(input_paths: list[str], work: Path) -> list[str]:
    """Copy candidates into the work dir under safe names; return /work paths."""
    staged: list[str] = []
    for i, src in enumerate(input_paths):
        dst = work / f"in_{i:04d}.bin"
        try:
            shutil.copy2(src, dst)
        except OSError:
            continue
        staged.append(f"/work/{dst.name}")
    return staged


def _export_script(bin_name: str) -> str:
    """Shell script that merges the profraw and exports llvm-cov JSON."""
    return (
        "cd /out && "
        "llvm-profdata merge -sparse /work/run.profraw -o /work/run.profdata && "
        f"shared=$(coverage_helper shared_libs -build-dir=/out "
        f"-object=/out/{bin_name} || true) && "
        f"llvm-cov export -instr-profile=/work/run.profdata -object=/out/{bin_name} "
        "$shared > /work/export.json"
    )


def _covered_functions(export_path: Path) -> set[str]:
    """Function names with a non-zero execution count in an llvm-cov export."""
    data = json.loads(export_path.read_text())
    functions = (data.get("data") or [{}])[0].get("functions", [])
    covered: set[str] = set()
    for fn in functions:
        if fn.get("count", 0) > 0:
            name = fn.get("name", "")
            # strip the "file.c:" prefix llvm-cov adds to static functions
            covered.add(name.split(":", 1)[-1] if ":" in name else name)
    return covered


def covered_lines(export_path: Path) -> dict[str, set[int]]:
    """file -> set of line numbers executed, from an llvm-cov export.

    Function-level reachability is not enough evidence for a big function the
    corpus already enters: `xmlParseStartTag2` is 89% covered, so "it ran" is
    true of almost any XML input and proves nothing. Line-level lets a
    candidate be judged against the exact lines that were dark.

    Uses llvm-cov's own rule -- the innermost region covering a line decides
    it. Every function has an outermost region spanning its whole body with
    the function's entry count, so any max/outer-region reading marks all of
    an executed function's lines as covered.
    """
    data = json.loads(export_path.read_text())
    out: dict[str, set[int]] = {}
    for fn in (data.get("data") or [{}])[0].get("functions", []):
        filenames = fn.get("filenames") or []
        if not filenames:
            continue
        spans = []
        for region in fn.get("regions") or []:
            if len(region) < 8:
                continue
            line_start, _c0, line_end, _c1, count, file_id, expanded_id, kind = region[:8]
            if kind != 0 or expanded_id or file_id:
                continue
            if line_end < line_start or line_end - line_start > 10000:
                continue
            spans.append((line_start, line_end, count))
        if not spans:
            continue
        spans.sort(key=lambda r: r[1] - r[0], reverse=True)
        counts: dict[int, int] = {}
        for line_start, line_end, count in spans:
            for line in range(line_start, line_end + 1):
                counts[line] = count
        name = filenames[0]
        marker = "/src/"
        rel = name.split(marker, 1)[1] if marker in name else name
        hit = out.setdefault(rel, set())
        for line, count in counts.items():
            if count > 0:
                hit.add(line)
    return out


def run_coverage_detail(input_paths: list[str]) -> tuple[set[str], dict[str, set[int]]]:
    """(covered function names, file -> covered lines) for `input_paths`."""
    result = _run_coverage(input_paths, detail=True)
    return result if isinstance(result, tuple) else (result, {})


def reached_new_functions(input_paths: list[str],
                          before: set[str]) -> tuple[set[str], set[str]]:
    """Return (covered, newly_reached) function names for `input_paths`."""
    covered = run_coverage(input_paths)
    return covered, covered - before
