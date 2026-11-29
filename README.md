# Vision 
Long fuzzing campaigns eventually hit a coverage
plateau: mutations keep rediscovering the same behaviors, while entire functionalities stay unreached because
getting there needs inputs unlike anything in the corpus. this project pairs the fuzzer with an LLM agent that is invoked only when such a plateau is detected, so its cost is paid only when plain mutation has stalled. When triggered, the agent workflow:
1. inspects the coverage reached so far;
2. maps that coverage to the codebase’s functionalities, identifying which are exercised and which are not;
3. generates new corpus entries that exercise the missing functionalities and injects them into the fuzzer’s queue.

Regular mutation then resumes from these new seeds, which can unblock coverage that the fuzzer alone could not reach.
The project is still under development and is currently being tested on OSS-Fuzz projects. Many of them have been fuzzed continuously for years and are likely to have plateaued, perfect target for us !!

# Current progress 
Our current target is [libxml2](https://introspector.oss-fuzz.com/project-profile?project=libxml2) , yes it's heavily fuzzed , but that's the exact point xd. If we can squeeze in extra 5-10 % coverage , then we got what we wanted .

currently we're sitting at 1% gained in a 2 hour fuzzing compaign , starting from the plateau'd oss-fuzz [corpus queue](https://storage.googleapis.com/libxml2-backup.clusterfuzz-external.appspot.com/corpus/libFuzzer/libxml2_xml/public.zip) . mainly because of bad unstable models (im routing a nerfed deepseek from some chinese router ) . We're still improving the pipeline without exploding it's complexity , to keep token consumption low . 

![stats](/assets/first_coverage.png) 

# Fuzzing Agent

LLM-guided fuzzing orchestrator built on AFL++ (and any OpenAI-compatible LLM endpoint).

The agent is **target-agnostic and corpus-source-agnostic**: everything
specific to a project lives in `agent/.env`. Real-world corpora (from your
own AFL++ sessions or OSS-Fuzz) are prepared by `ofm corpus pull` in
the repo root — the agent itself never changes.

## Layout

The package is layered: each row only depends on the rows above it.

| Package | Role |
|---|---|
| `config/` | Every tunable, read from the environment (`settings.py`) plus the `.env` loading (`env.py`) |
| `utils/` | Cross-cutting helpers with no agent knowledge: `docker`, `hashing`, `scratch` |
| `core/` | **Deterministic ground truth — calls no LLM.** `corpus` (which inputs exist) · `edges` (afl-showmap + cache) · `snapshot` (the per-cycle picture) · `target` (how an input reaches the process) · `validate` (keep only coverage-adding inputs) · `replay` (llvm-cov: did we reach THAT function?) · `minimize` (afl-cmin) |
| `analysis/` | **Deterministic interpretation — also no LLM.** `digest` (llvm-cov digest) · `gcov` · `subsystems` (which code is dark, and its source) · `harness` (follow the harness's includes to learn the input format) |
| `llm/` | The hardened provider client: `client` (model fallback + retries), `json_parse` (recover JSON from messy replies), `errors` |
| `strategy/` | **LLM-backed proposals.** `research` (pre-campaign study → durable notes) · `mapping` (coverage → dark features) · `generation` (dark feature → inputs) · `structured` (deterministic header sweeps) · `types` (`Candidate`, `Hypothesis`, `AttackSurface`) |
| `loop/` | The cycle: `brief` (system prompt + per-cycle brief) · `tools` + `schemas` (what the model can call) · `react` and `graph` (two interchangeable drivers) · `memory` · `context` |
| `cli/` | Entry points: `main` (the orchestrator CLI), `status` |

Nothing above `strategy/` is needed to answer a factual question about the
target, which is what keeps `core/` and `analysis/` testable without a
provider key.

### Entry points

```bash
python -m agent.orchestrator --langgraph --once   # one agent cycle
python -m agent.research --status                 # show the research notes
python -m agent.minimize --in <queue> --out <dir> # cmin a queue
```

These three modules are thin shims over `cli.main`, `strategy.research` and
`core.minimize` respectively.

## Running a campaign

`agent.campaign` owns the clock: it starts a fuzzing campaign, lets it run,
and interrupts it on a timer with agent cycles. The OSS-Fuzz machinery
(builds, the AFL process, corpus minimization, coverage replay, digests)
comes from [oss-fuzz-manager](../oss-fuzz-manager), which this drives as a
library.

```bash
export OFM_CONFIG=/path/to/oss-fuzz-manager/ofm.toml

python -m agent.campaign \
    --run-dir runs/today --seconds 3600 --cycle-interval 900 \
    --foreign corpus/pulled
```

The control arm is the same command with `--no-agent`: same clock, same
coverage snapshots, no cycles.

### Research is done once per target

Before the fuzzer starts, the agent studies the target: input format,
subsystems, which features are gated behind what. Those notes describe the
*target*, not the run, so they are written once to
`agent/.research/<project>_<fuzzer>.json` and reused by every later cycle
and every later campaign.

```bash
python -m agent.campaign --run-dir runs/prep --research-only
python -m agent.campaign --run-dir runs/prep --research-only --refresh-research
```

Doing it ahead of time is worth it: on libexif this step took thirteen
minutes, and when it ran inside the campaign that was a fifth of the hour
spent reading source while the fuzzer waited. A copy of the notes is left
in each run directory so a run stays readable after the cache moves on.

Each cycle minimizes the live queue, resolves the freshest coverage digest,
runs one `agent.orchestrator --once` under a wall-clock cap, and offers
whatever it accepted to the running fuzzer through AFL's `-F` directory,
which AFL imports mid-run. Results land in `campaign_result.json`,
`tick_report/progress.html` and the per-cycle logs.

## Setup

All configuration lives in a single `.env` file in this directory
(see `.env.example` for every knob and its default). It is loaded
automatically; exported environment variables still take precedence.

```sh
cp .env.example .env      # then edit: API key, target command, paths
pip install -r requirements.txt
```

Optional: `FUZZ_SOURCE_DIR` (target source, improves mapper/generator),
`FUZZ_LLM_MODEL` (default gpt-4o), `FUZZ_GEN_BATCH_SIZE`, `FUZZ_PLATEAU_CYCLES`.

Any OpenAI-compatible router works via `OPENAI_BASE_URL` in `.env`
(e.g. CunAI `https://www.cun.ai/v1`, OpenRouter, Ollama).

## Run

```sh
python -m agent.orchestrator --once              # single fixed-pipeline cycle
python -m agent.orchestrator --interval 3600     # hourly loop (fixed pipeline)
python -m agent.orchestrator --agentic --once    # single LLM-driven cycle (ReAct)
python -m agent.orchestrator --agentic --interval 3600  # hourly agentic loop
python -m agent.orchestrator --langgraph --once  # LangGraph workflow (recommended)
python -m agent.orchestrator --langgraph --interval 3600  # hourly LangGraph loop
python -m tests.smoke_test                       # offline test (mocked LLM)
python -m tests.agentic_test                     # offline test of the ReAct loop
```

In `--agentic` mode the LLM gets a cycle brief (coverage numbers, plateau
status, previously failed hypotheses) plus tools (`get_corpus_coverage`,
`map_coverage_to_functionality`, `propose_new_attack_surfaces`,
`generate_inputs`, `validate_candidates`, `finalize_cycle`) and decides its
own sequence of actions. Guardrails: max `FUZZ_AGENT_MAX_STEPS` tool actions
(default 10) and forced `finalize_cycle` if the budget is exhausted.

## Output

- `./accepted/` — validated, coverage-adding inputs (injection into a live
  AFL++ queue is deliberately deferred)
- `./cycle_report.json` — per-cycle stats and verdicts
- `./agent_memory.json` — hypothesis/plateau history

## Notes

- Target invocation modes: `@@` (argv file), `-f @@` (target opens the file
  itself), `@-` (file path in place of the marker), or no marker → input
  piped to stdin. For an OSS-Fuzz target it is always `@@`, and `FUZZ_TARGET_CMD`
  comes from `resolve().campaign_cmd` rather than being assembled here —
  how a target is fed is part of knowing what kind of target it is.
- **A target that returns no signal raises.** After the first
  `SIGNAL_SAMPLE` freshly measured inputs, `assert_signal()` fails the
  snapshot if every map is empty (the input never reached the target) or
  every map is identical (the target ran but never saw the input). Both
  otherwise look like a corpus of uninteresting inputs: nothing is ever
  accepted, no error appears anywhere, and the campaign reports zeroes for
  as long as you let it run. This invariant knows nothing about the target,
  which is what makes it worth having — it catches a wrong build directory,
  a missing placeholder, an uninstrumented binary and a sanitizer aborting
  at startup with the same assertion. `agent/tests/signal_test.py` pins it.

## Real-world onboarding

Everything below requires **zero code changes** — only `agent/.env` edits.

### 1. Point the agent at your target

```ini
FUZZ_TARGET_CMD=/work/myproj/fuzz_target @@     # or "-f @@" / stdin mode
FUZZ_TARGET_DIR=/work/myproj
FUZZ_SOURCE_DIR=/work/myproj/src                # optional, improves LLM context
```

### 2. Start fuzzing yourself (AFL++)

```sh
afl-fuzz -i seeds/ -o /work/myproj/afl_out -- /work/myproj/fuzz_target @@
```

Then let the agent consume/refine that session:

```ini
FUZZ_CORPUS_DIR=/work/myproj/afl_out   # sync dirs understood natively
```

### 3. Pull a corpus from OSS-Fuzz and continue on it

From the repo root (the tool lives outside `agent/` on purpose):

```sh
# official path (needs gcloud auth; see OSS-Fuzz "Accessing Corpora" docs)
ofm corpus pull --gcloud \
  "gs://<project>-corpus.clusterfuzz-external.appspot.com/libFuzzer/<fuzz_target>" \
  --project <project>

# or any public seed-corpus zip
ofm corpus pull --url https://.../<target>_seed_corpus.zip --out corpus/

# or from a local dir / zip / AFL++ session
ofm corpus pull --from ~/afl_out --out corpus/
```

The tool flattens AFL++ sync layouts, drops `fuzzer_stats`/crash/hang
garbage, dedupes by hash, and lands inputs in `agent/corpus/<project>/`.
Then set `FUZZ_CORPUS_DIR=./corpus` (the default) and run the agent.

### 4. Per-project workspaces

Use absolute paths in `.env` so memory/reports don't tangle between projects:

```ini
FUZZ_CORPUS_DIR=/work/myproj/corpus
FUZZ_STAGING_DIR=/work/myproj/staging
FUZZ_ACCEPTED_DIR=/work/myproj/accepted
FUZZ_MEMORY_PATH=/work/myproj/agent_memory.json
FUZZ_REPORT_PATH=/work/myproj/cycle_report.json
```

### 5. Function/line coverage for real targets

Build a gcov copy of the target once and point the agent at it:

```sh
mkdir /work/myproj/gcov && cd /work/myproj/gcov
CC=gcc CFLAGS="--coverage" <your normal build>
```

```ini
FUZZ_GCOV_BUILD_DIR=/work/myproj/gcov
FUZZ_GCOV_TARGET_CMD=./fuzz_target @@
```

### 6. Sanitizer builds

Point `FUZZ_TARGET_CMD` at your ASan/UBSan build; crash inputs get flagged
by the validator (empty edge sets + nonzero rc) and never enter the corpus.
Crash triage is a future module — the validator currently just rejects them.
- Candidate inputs are capped at `FUZZ_MAX_INPUT_SIZE` bytes; the validator
  has an execution budget (`FUZZ_VALIDATE_BUDGET`) per cycle.
