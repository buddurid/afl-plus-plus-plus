"""Coverage-preserving corpus minimization via afl-cmin.

Given a directory of inputs (the campaign queue), produce a much smaller set
with the SAME edge coverage. Dropping inputs that add no unique edges shrinks
a queue dramatically without losing anything, so the fuzzer spends its energy
mutating a tight, high-value set and the agent reasons over a sharper corpus.

Runs inside the same container image as the campaign, so the identical
instrumented target does the measuring.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from ..config import CONFIG
from ..utils import docker


class MinimizeError(RuntimeError):
    pass


def available() -> bool:
    """True when a minimization build + binary are configured."""
    return bool(CONFIG.minimize_build_dir and CONFIG.minimize_bin)


def _container_target_cmd() -> str:
    """The cmin target command, in CONTAINER paths (the build mounts at /out)."""
    if CONFIG.minimize_target_cmd:
        return CONFIG.minimize_target_cmd
    if "@@" in CONFIG.target_cmd.split():
        return f"/out/{CONFIG.minimize_bin} @@"
    return f"/out/{CONFIG.minimize_bin}"


def minimize_corpus(in_dir: str, out_dir: str, timeout: int | None = None,
                    min_files: int | None = None) -> dict:
    """Minimize `in_dir` into `out_dir`, keeping edge coverage identical.

    Returns {"input": n, "output": m, "skipped": bool}. `out_dir` is recreated
    fresh (afl-cmin refuses a non-empty output dir). When the input is already
    at or below `min_files` it is a no-op copy.
    """
    if not available():
        raise MinimizeError("minimization not configured "
                            "(FUZZ_MINIMIZE_BUILD_DIR/FUZZ_MINIMIZE_BIN)")

    in_path = Path(in_dir).resolve()
    out_path = Path(out_dir).resolve()
    if not in_path.is_dir():
        raise MinimizeError(f"input dir does not exist: {in_path}")

    files = [p for p in in_path.iterdir() if p.is_file()]
    n_in = len(files)
    min_files = CONFIG.minimize_min_queue if min_files is None else min_files

    if out_path.exists():
        shutil.rmtree(out_path, ignore_errors=True)
    out_path.mkdir(parents=True, exist_ok=True)

    # Already small enough: nothing to gain, just mirror the input.
    if n_in <= min_files:
        for f in files:
            shutil.copy2(f, out_path / f.name)
        return {"input": n_in, "output": n_in, "skipped": True}

    work = out_path.parent / (out_path.name + "_work")
    if work.exists():
        shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    cmin_out = work / "cmin_out"

    timeout = timeout or CONFIG.minimize_timeout
    try:
        proc = docker.run(
            CONFIG.minimize_image,
            ["bash", "-c", _cmin_script()],
            volumes={
                str(Path(CONFIG.minimize_build_dir).resolve()): "/out",
                str(in_path): "/cmin_in:ro",
                str(work): "/work",
            },
            env={
                "AFL_SKIP_CPUFREQ": "1",
                "AFL_I_DONT_CARE_ABOUT_MISSING_CRASHES": "1",
                "AFL_IGNORE_PROBLEMS": "1",
                "AFL_NO_UI": "1",
                "ASAN_OPTIONS": "detect_leaks=0:symbolize=0",
            },
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as e:
        raise MinimizeError(f"afl-cmin timed out after {timeout}s") from e

    if proc.returncode != 0 or not cmin_out.is_dir():
        tail = (proc.stdout or "")[-500:] + (proc.stderr or "")[-500:]
        raise MinimizeError(f"afl-cmin failed (rc={proc.returncode}): {tail}")

    n_out = 0
    for f in sorted(cmin_out.iterdir()):
        if f.is_file():
            shutil.copy2(f, out_path / f.name)
            n_out += 1
    shutil.rmtree(work, ignore_errors=True)
    return {"input": n_in, "output": n_out, "skipped": False}


def _cmin_script() -> str:
    """The in-container command: clear stale output, run cmin, hand back /work.

    The chown must happen in THIS container: afl-cmin creates its output tree
    as root and we read it from the host immediately afterwards.
    """
    return (
        "rm -rf /work/cmin_out; "
        f"/out/afl-cmin -i /cmin_in -o /work/cmin_out "
        f"-t {CONFIG.exec_timeout * 1000} -- {_container_target_cmd()}; "
        "rc=$?; "
        f"{docker.chown_command('/work')}; "
        "exit $rc"
    )


def main() -> None:
    """CLI: `python -m agent.minimize --in <queue> --out <corpus>`."""
    import argparse
    import json

    ap = argparse.ArgumentParser(
        description="coverage-preserving corpus minimization")
    ap.add_argument("--in", dest="in_dir", required=True)
    ap.add_argument("--out", dest="out_dir", required=True)
    ap.add_argument("--min-files", type=int, default=None)
    ap.add_argument("--timeout", type=int, default=None)
    args = ap.parse_args()

    try:
        res = minimize_corpus(args.in_dir, args.out_dir,
                              timeout=args.timeout, min_files=args.min_files)
    except MinimizeError as e:
        print(f"minimize error: {e}")
        raise SystemExit(2)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
