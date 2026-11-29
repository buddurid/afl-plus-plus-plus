"""Run a fuzzing campaign and feed it with agent cycles.

This is the orchestrator one level up from `agent.orchestrator`: it owns the
clock. oss-fuzz-manager supplies the OSS-Fuzz machinery -- builds, the AFL
process, corpus minimization, coverage replay -- and this module decides
when to interrupt the fuzzer's monologue with something the agent thought
of.

    python -m agent.campaign --run-dir runs/today --seconds 3600 \
        --cycle-interval 900 --foreign corpus/pulled

The shape of a cycle:

    minimize the live queue        a tight corpus with the same edges
    resolve the freshest digest    what is dark *now*, not last week
    run one agent cycle            a subprocess, capped, SIGTERM first
    inject what it accepted        into AFL's -F dir, imported mid-run
    snapshot coverage              so the next cycle sees its own effect
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from ossfuzz_manager.campaign import Campaign, Injector, imported_inputs, read_stats
from ossfuzz_manager.build import resolve
from ossfuzz_manager.config import Target
from ossfuzz_manager.corpus import minimize
from ossfuzz_manager.coverage import Snapshot, Timeline, count_inputs, measure
from ossfuzz_manager.report import render_progress
from ossfuzz_manager.utils import OfmError

REPO = Path(__file__).resolve().parents[1]

#: Where research notes live between runs. They describe the TARGET -- its
#: input format, its subsystems, which features are gated behind what -- so
#: they outlive any one campaign. Keeping them in the run directory meant
#: every fresh run dir paid for them again: thirteen minutes, on libexif,
#: for facts that had not changed.
RESEARCH_DIR = Path(os.environ.get("FUZZ_RESEARCH_DIR", REPO / "agent" / ".research"))


def log(msg: str) -> None:
    print(f"[campaign] {time.strftime('%H:%M:%S')} {msg}", flush=True)


# ---------------------------------------------------------------------- #
# one agent cycle
# ---------------------------------------------------------------------- #

@dataclass
class CycleResult:
    cycle: int
    status: str
    duration_sec: float
    report: dict = field(default_factory=dict)
    injected: int = 0
    queue: object = None
    imported_delta: object = None
    edges_delta: object = None

    @property
    def accepted(self):
        for key in ("accepted", "accepted_this_cycle", "num_accepted"):
            if key in self.report:
                return self.report[key]
        return None

    @property
    def summary(self) -> str:
        return str(self.report.get("summary", ""))[:200]


def run_agent_cycle(cycle: int, run_dir: Path, env: dict, cap_sec: int,
                    mode: str = "sdk") -> CycleResult:
    """One `agent.orchestrator --once`, in its own process.

    A subprocess rather than an in-process call so a cycle that wedges can
    be capped without taking the campaign down with it: SIGTERM first, which
    the orchestrator handles by finalizing and writing whatever it has, then
    SIGKILL only if it ignores that.
    """
    report_path = Path(env["FUZZ_REPORT_PATH"])
    # A stale report must not be read as this cycle's result.
    report_path.unlink(missing_ok=True)
    log_path = run_dir / f"agent_cycle_{cycle:02d}.log"

    started = time.time()
    proc = subprocess.Popen(
        [sys.executable, "-m", "agent.orchestrator", f"--{mode}", "--once"],
        cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True)
    status = "ok"
    try:
        out, err = proc.communicate(timeout=cap_sec)
        if proc.returncode != 0:
            status = f"rc={proc.returncode}"
    except subprocess.TimeoutExpired:
        status = "capped"
        proc.terminate()
        try:
            out, err = proc.communicate(timeout=90)
        except subprocess.TimeoutExpired:
            proc.kill()
            out, err = proc.communicate()
        err = (err or "") + f"\n[campaign] cycle capped at {cap_sec}s\n"
    log_path.write_text((out or "") + "\n---STDERR---\n" + (err or ""))

    report = {}
    if report_path.is_file():
        try:
            report = json.loads(report_path.read_text())
        except (OSError, json.JSONDecodeError):
            log(f"cycle {cycle}: report unreadable")
    return CycleResult(cycle=cycle, status=status,
                       duration_sec=round(time.time() - started, 1),
                       report=report)


def target_env(target: Target, functions: list[str] | None = None) -> dict:
    """Everything about the target that ofm can work out for itself.

    This used to be nine settings in .env -- six build paths plus the source
    directory, the harness file and the project's symbol prefixes -- which
    had to be edited in lockstep on every retarget and disagreed silently
    when they were not. `ofm target` resolves all of them from a project and
    a harness name, so those two are the only things anybody states.

    `functions` is the function list from the current coverage digest; given
    it, the symbol prefixes are measured from the target's own symbols
    rather than guessed from its name.
    """
    resolved = resolve(target, functions)
    env = {
        "FUZZ_COVERAGE_BIN": target.fuzzer,
        "FUZZ_COVERAGE_DIR": str(resolved.coverage_dir),
        "FUZZ_MINIMIZE_BIN": target.fuzzer,
        "FUZZ_MINIMIZE_BUILD_DIR": str(resolved.campaign_dir),
        "FUZZ_TARGET_DIR": str(resolved.campaign_dir),
        # From ofm, not assembled here: how a target is fed is part of
        # knowing what kind of target it is, and ofm is what knows that.
        # Building this string locally once cost a whole campaign -- it
        # dropped the "@@" placeholder, so every showmap piped to a stdin
        # the harness never reads and timed out at 5s apiece.
        "FUZZ_TARGET_CMD": resolved.campaign_cmd,
        "FUZZ_SYMBOL_PREFIXES": ",".join(resolved.symbol_prefixes),
    }
    # Leave a stale .env value in place rather than blanking the setting:
    # a build whose source mount was cleaned should not silently turn into
    # "there is no source", which reads as a target with nothing to read.
    if resolved.source_dir:
        env["FUZZ_SOURCE_DIR"] = str(resolved.source_dir)
    else:
        log("source directory not found; keeping FUZZ_SOURCE_DIR from .env")
    if resolved.harness_file:
        env["FUZZ_HARNESS_FILE"] = str(resolved.harness_file)
    else:
        log("harness file not found; keeping FUZZ_HARNESS_FILE from .env")
    return env


def _digest_functions(digest_dir) -> list[str] | None:
    """Function names from a coverage digest, for symbol-prefix detection."""
    if not digest_dir:
        return None
    try:
        from ossfuzz_manager.coverage import Digest

        return [f.name for f in Digest.load(digest_dir).functions]
    except Exception:                              # noqa: BLE001 - optional
        return None


def cycle_env(run_dir: Path, digest_dir, corpus_dir: Path, queue_dir: Path,
              output_dir: Path, target: Target | None = None,
              research: Path | None = None) -> dict:
    """The agent's environment for one cycle.

    Everything the agent reads about *where* things are is computed here, so
    a stale value in .env or in the ambient environment cannot win. The
    agent's own knobs (model, budgets, gates) still come from .env.
    """
    env = dict(os.environ)
    if target is not None:
        env.update(target_env(target, _digest_functions(digest_dir)))
    research = (research if research is not None
                else (research_path(target) if target is not None
                      else run_dir / "research_notes.json"))
    env.update({
        "FUZZ_OSSFUZZ_REPORT_DIR": str(digest_dir or ""),
        "FUZZ_CORPUS_DIR": str(corpus_dir),
        "FUZZ_ACCEPTED_DIR": str(output_dir),
        "FUZZ_LIVE_QUEUE_DIRS": str(queue_dir),
        "FUZZ_STAGING_DIR": str(run_dir / "staging"),
        "FUZZ_MEMORY_PATH": str(run_dir / "agent_memory.json"),
        "FUZZ_REPORT_PATH": str(run_dir / "cycle_report.json"),
        "FUZZ_RESEARCH_PATH": str(research),
        "FUZZ_CYCLE_LOG": str(run_dir / "cycle_steps.log"),
        "ASAN_OPTIONS": "detect_leaks=0:symbolize=0",
    })
    return env


def research_path(target: Target, base: Path | None = None) -> Path:
    """The notes file for one project/harness pair."""
    directory = Path(base) if base else RESEARCH_DIR
    return directory / f"{target.project}_{target.fuzzer}.json"


def has_research(path: Path) -> bool:
    """A notes file with something in it, as opposed to an empty stub."""
    try:
        return path.is_file() and path.stat().st_size > 2
    except OSError:
        return False


def run_research(run_dir: Path | None, env: dict, *, cap_sec: int = 1800,
                 refresh: bool = False) -> bool:
    """Study the target. Returns True when usable notes exist afterwards.

    Notes are a property of the target, not of the run, so they are written
    once per project/harness and reused by every later cycle and every later
    campaign. `refresh` forces the work again, for a target whose source has
    moved on.
    """
    notes = Path(env["FUZZ_RESEARCH_PATH"])
    notes.parent.mkdir(parents=True, exist_ok=True)
    if has_research(notes) and not refresh:
        age_days = (time.time() - notes.stat().st_mtime) / 86400
        log(f"research: reusing {notes.name} ({age_days:.1f} days old)")
        return True

    log(f"research: studying the target -> {notes}")
    started = time.time()
    try:
        proc = subprocess.run([sys.executable, "-m", "agent.research"],
                              cwd=REPO, env=env, capture_output=True,
                              text=True, timeout=cap_sec)
        target_log = (run_dir or notes.parent) / "research.log"
        target_log.write_text(
            (proc.stdout or "") + "\n---STDERR---\n" + (proc.stderr or ""))
    except subprocess.TimeoutExpired:
        log(f"research timed out after {cap_sec}s; continuing without notes")
        return has_research(notes)

    took = time.time() - started
    if has_research(notes):
        log(f"research: done in {took:.0f}s, reused from here on")
        return True
    log(f"research produced nothing usable after {took:.0f}s "
        f"(rc={proc.returncode}); cycles will run without notes")
    return False


# ---------------------------------------------------------------------- #
# the campaign
# ---------------------------------------------------------------------- #

def _int(stats: dict, key: str):
    try:
        return int(stats.get(key, ""))
    except (TypeError, ValueError):
        return None


def run(target: Target, run_dir: Path, *, seconds: int, cycle_interval: int,
        cap_sec: int, mode: str = "sdk", with_agent: bool = True,
        seeds: Path | None = None, foreign_dirs: list[Path] | None = None,
        container_name: str = "agent_campaign", skip_growth_pct: float = 0.0,
        warmup: int = 180, tick: bool = True,
        baseline_corpus: Path | None = None,
        refresh_research: bool = False) -> list[CycleResult]:
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    campaign_out = run_dir / "afl_out"
    inject_dir = run_dir / "inject"
    corpus_dir = run_dir / "corpus"
    output_dir = run_dir / "accepted"
    output_dir.mkdir(parents=True, exist_ok=True)
    seed_dir = Path(seeds) if seeds else run_dir / "in_seed"
    seed_dir.mkdir(parents=True, exist_ok=True)
    if not any(seed_dir.iterdir()):
        # AFL needs something in -i; the real corpus arrives through -F.
        (seed_dir / "seed").write_bytes(b"\n")

    timeline = Timeline.load(run_dir / "tick_report")
    injector = Injector(inject_dir=inject_dir, mirror_dir=corpus_dir,
                        prefix="agent")
    results: list[CycleResult] = []

    campaign = Campaign(
        target=target, campaign_out=campaign_out, seed_dir=seed_dir,
        inject_dir=inject_dir,
        foreign_dirs=[Path(p) for p in (foreign_dirs or [])],
        container_name=container_name, seconds=seconds,
        log_path=run_dir / "campaign.log")

    def take_tick(label: str, corpus: Path | None = None) -> None:
        if not tick:
            return
        campaign.chown()
        queue = Path(corpus) if corpus else campaign.queue_dir()
        if not queue.is_dir():
            return
        index = timeline.next_tick
        digest = measure(target, queue, timeline.tick_dir(index))
        timeline.append(Snapshot.of(digest, index, count_inputs(queue), label,
                                    timeline.baseline()))
        render_progress(timeline.snapshots,
                        timeline.directory / "progress.html",
                        f"{target.project}/{target.fuzzer} coverage")
        timeline.log_last()

    # Study the target BEFORE the fuzzer starts, and before the clock does.
    # Research took thirteen minutes of a sixty-minute campaign when it ran
    # afterwards -- a fifth of the run spent reading source while AFL waited
    # for a cycle that could no longer fit. The notes are kept per target,
    # so this is paid once and every later campaign starts informed.
    notes = research_path(target)
    if with_agent:
        run_research(run_dir, cycle_env(
            run_dir, None, corpus_dir, campaign.queue_dir(), output_dir,
            target, notes), refresh=refresh_research)
        if has_research(notes):
            # A copy in the run directory, so a run stays readable on its
            # own once the cache has moved on.
            try:
                (run_dir / "research_notes.json").write_text(notes.read_text())
            except OSError:
                pass

    with campaign.start(warmup=warmup):
        # Baseline BEFORE the first cycle. Snapshots otherwise exist only
        # after a cycle, so cycle 1 would have no coverage of its own and
        # would fall back to whatever static path .env happens to name.
        if tick:
            # Tick 0 is what every later number is a gain over. Prefer the
            # corpus the campaign resumed from: measuring against the live
            # queue three minutes in silently credits the import to the
            # fuzzer and makes runs with different warmups incomparable.
            if baseline_corpus:
                log(f"baseline tick: {baseline_corpus}")
                take_tick("resumed corpus", corpus=Path(baseline_corpus))
            else:
                log("baseline tick (live queue; no --baseline-corpus given)")
                take_tick("baseline")

        prev_stats = read_stats(target, campaign_out)
        slot = 0
        while True:
            slot += 1
            while campaign.elapsed() < slot * cycle_interval and not campaign.finished:
                time.sleep(5)
            if campaign.finished or campaign.remaining() <= 0:
                log("campaign over")
                break

            if not with_agent:
                log(f"slot {slot}: control arm")
                take_tick(f"slot {slot}")
                results.append(CycleResult(slot, "control", 0.0))
                continue

            # A cycle that cannot finish before AFL exits produces inputs
            # nothing will ever fuzz, and records them as if it had.
            if campaign.remaining() < cap_sec * 0.5:
                log(f"slot {slot}: skipped — only {campaign.remaining():.0f}s "
                    f"left, under half the {cap_sec}s cap")
                results.append(CycleResult(slot, "skipped: campaign ending", 0.0))
                break

            growth = timeline.growth_pct("branches")
            if skip_growth_pct > 0 and growth is not None and growth > skip_growth_pct:
                log(f"slot {slot}: skipped — coverage grew {growth:.2f}%; "
                    "letting AFL work")
                results.append(CycleResult(slot, f"skipped: growing {growth:.2f}%", 0.0))
                take_tick(f"slot {slot} (skipped)")
                continue

            log(f"=== cycle {slot} ==="
                + (f" (growth {growth:.2f}%)" if growth is not None else ""))
            campaign.chown()
            working_corpus = corpus_dir
            try:
                minimize(target, campaign.queue_dir(), corpus_dir)
            except OfmError as exc:
                log(f"minimize failed ({exc}); using the live queue")
                working_corpus = campaign.queue_dir()

            digest_dir = timeline.latest_digest_dir()
            if digest_dir is None:
                log("no digest yet — the agent will have no target pools")
            env = cycle_env(run_dir, digest_dir, working_corpus,
                            campaign.queue_dir(), output_dir, target, notes)
            result = run_agent_cycle(slot, run_dir, env, cap_sec, mode=mode)
            result.injected = injector.inject_dir_contents(output_dir)

            campaign.chown()
            stats = read_stats(target, campaign_out)
            result.queue = _int(stats, "corpus_count")
            for key, attr in (("corpus_imported", "imported_delta"),
                              ("edges_found", "edges_delta")):
                now, before = _int(stats, key), _int(prev_stats, key)
                if now is not None and before is not None:
                    setattr(result, attr, now - before)
            prev_stats = stats or prev_stats
            results.append(result)
            log(f"cycle {slot}: {result.status} accepted={result.accepted} "
                f"injected={result.injected} queue={result.queue} "
                f"imported_delta={result.imported_delta}")
            take_tick(f"after cycle {slot}")

    campaign.chown()
    if tick:
        take_tick("final")
    stats = read_stats(target, campaign_out)
    landed = imported_inputs(campaign.queue_dir(), inject_dir)
    injected_total = sum(r.injected for r in results)
    log(f"done: {injected_total} injected, {len(landed)} reached the queue")
    (run_dir / "campaign_result.json").write_text(json.dumps({
        "cycles": [vars(r) | {"accepted": r.accepted, "summary": r.summary}
                   for r in results],
        "stats": stats,
        "injected": injected_total,
        "imported": [{"offered": a, "queued": b} for a, b in landed],
    }, indent=1, default=str))
    return results


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="agent.campaign",
        description="Run a fuzzing campaign with agent cycles on a timer")
    p.add_argument("--run-dir", required=True,
                   help="where this run writes; research notes are kept "
                        "per target, outside it")
    p.add_argument("--seconds", type=int, default=3600)
    p.add_argument("--cycle-interval", type=int, default=900)
    p.add_argument("--cap-sec", type=int, default=780,
                   help="per-cycle wall clock cap")
    p.add_argument("--mode", default="sdk", choices=["sdk", "langgraph", "agentic"])
    p.add_argument("--no-agent", action="store_true",
                   help="control arm: same clock and snapshots, no cycles")
    p.add_argument("--seeds", help="AFL -i dir (one input is enough)")
    p.add_argument("--foreign", action="append",
                   help="extra -F dir, e.g. the corpus being resumed from")
    p.add_argument("--baseline-corpus",
                   help="corpus to measure tick 0 against (normally the same "
                        "directory passed to --foreign)")
    p.add_argument("--container-name", default="agent_campaign")
    p.add_argument("--skip-growth-pct", type=float, default=0.0)
    p.add_argument("--warmup", type=int, default=180)
    p.add_argument("--no-tick", action="store_true")
    p.add_argument("--config", help="ofm.toml (default: OFM_CONFIG or nearest)")
    p.add_argument("--research-only", action="store_true",
                   help="study the target, save the notes, and stop")
    p.add_argument("--refresh-research", action="store_true",
                   help="redo the research even if notes already exist")
    args = p.parse_args(argv)

    try:
        target = Target.load(args.config)

        if args.research_only:
            run_dir = Path(args.run_dir)
            run_dir.mkdir(parents=True, exist_ok=True)
            notes = research_path(target)
            ok = run_research(run_dir, cycle_env(
                run_dir, None, run_dir / "corpus", run_dir / "queue",
                run_dir / "accepted", target, notes),
                refresh=args.refresh_research)
            print(f"[campaign] notes {'ready' if ok else 'MISSING'}: {notes}")
            return 0 if ok else 1

        run(target, Path(args.run_dir),
            seconds=args.seconds, cycle_interval=args.cycle_interval,
            cap_sec=args.cap_sec, mode=args.mode, with_agent=not args.no_agent,
            seeds=Path(args.seeds) if args.seeds else None,
            foreign_dirs=[Path(x) for x in (args.foreign or [])],
            container_name=args.container_name,
            skip_growth_pct=args.skip_growth_pct,
            warmup=args.warmup, tick=not args.no_tick,
            baseline_corpus=(Path(args.baseline_corpus)
                             if args.baseline_corpus else None),
            refresh_research=args.refresh_research)
    except OfmError as exc:
        print(f"[campaign] {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\n[campaign] interrupted", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
