"""Offline test for gcov-backed function/line coverage.

Prereq (done by setUp): gcc --coverage build of AFL++ test-instr in /tmp.

Run: .venv/bin/python -m agent.tests.gcov_test
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

GCOV_DIR = "/tmp/opencode/gcov_build_test"
SRC = "/home/buddurid/Desktop/projects/afl+++/AFLplusplus/test-instr.c"


def build_gcov_target() -> None:
    shutil.rmtree(GCOV_DIR, ignore_errors=True)
    os.makedirs(GCOV_DIR)
    subprocess.run(
        ["gcc", "--coverage", "-o", "test-instr-gcov", SRC],
        cwd=GCOV_DIR, check=True,
    )


def main() -> int:
    build_gcov_target()

    from agent import config as C
    C.CONFIG.gcov_build_dir = GCOV_DIR
    C.CONFIG.gcov_target_cmd = "./test-instr-gcov -f @@"
    C.CONFIG.exec_timeout = 5

    from agent.analysis.gcov import run_with_gcov, analyze_source_coverage

    def build_cmd(path: str) -> list[str]:
        return ["./test-instr-gcov", "-f", path]

    # --- single input attribution ---
    p0 = os.path.join(GCOV_DIR, "in0")
    p1 = os.path.join(GCOV_DIR, "in1")
    open(p0, "wb").write(b"0")
    open(p1, "wb").write(b"1")

    r0 = run_with_gcov(build_cmd(p0))
    r1 = run_with_gcov(build_cmd(p1))
    assert r0 is not None and r1 is not None, "gcov run failed"
    assert "main" in r0.functions and r0.functions["main"] >= 1
    assert 71 in r0.lines, f"line 71 (case '0') not in {sorted(r0.lines)}"
    assert 71 not in r1.lines, "line 71 should not be hit by input '1'"
    assert 75 in r1.lines, f"line 75 (case '1') not in {sorted(r1.lines)}"
    assert 75 not in r0.lines, "line 75 should not be hit by input '0'"
    print("per-input attribution OK:")
    print("  input '0': lines", sorted(r0.lines))
    print("  input '1': lines", sorted(r1.lines))

    # --- corpus aggregation + zero-cov ---
    cov = analyze_source_coverage(
        [("seed0", b"0"), ("seed1", b"1")], build_cmd
    )
    assert cov is not None
    assert cov.all_functions >= {"main"}
    assert (71 in [l for _, l in cov.all_lines]) or any(
        71 in r.lines for r in cov.per_input.values()
    )
    # only main exists in this target, so zero-cov is empty here
    print("aggregate functions:", sorted(cov.all_functions))
    print("zero-cov functions:", sorted(cov.zero_cov_functions) or "(none)")
    print("\nrendered LLM context:\n" + cov.render_for_llm())

    # --- snapshot integration ---
    from agent import config as C2
    work = "/tmp/opencode/gcov_snap"
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(f"{work}/corpus")
    open(f"{work}/corpus/seedA", "wb").write(b"A")
    os.environ["FUZZ_TARGET_CMD"] = "./test-instr -f @@"
    C2.CONFIG.target_cmd = "./test-instr -f @@"
    C2.CONFIG.target_dir = "/home/buddurid/Desktop/projects/afl+++/AFLplusplus"
    C2.CONFIG.corpus_dir = f"{work}/corpus"
    from agent.core import analyze
    snap = analyze()
    assert snap.num_edges > 0
    assert snap.source_coverage is not None, "source_coverage missing in snapshot"
    assert "main" in snap.source_coverage.all_functions
    print("\nsnapshot integration OK — edges:", snap.num_edges,
          "| functions:", sorted(snap.source_coverage.all_functions))
    print("\nGCOV TEST PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
