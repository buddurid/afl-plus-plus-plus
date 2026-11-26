"""The agent's configuration schema.

One dataclass, grouped by concern. Every field is read from an environment
variable (see `agent.config.env` for precedence), so a new target is described
entirely by an .env file — nothing in the code is target-specific.

Field groups, in the order a cycle uses them:

    target      what to run, and how to hand it an input
    corpus      where inputs live on disk
    coverage    how coverage is measured (edges, functions, lines)
    harness     the input's structure, for structured generation
    llm         provider, models, timeouts
    generation  how many candidates, how big, how long to spend
    analysis    heuristics for ranking dark code
    cycle       budgets and loop control
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from .env import env, env_float, env_int


@dataclass
class Config:
    # --- Target under test -------------------------------------------------
    # Command template executed to run the target on one input.
    # "@@" is replaced with the input file path (AFL++ convention);
    # "@-" passes the path but keeps stdin; neither means "pipe to stdin".
    target_cmd: str = env("FUZZ_TARGET_CMD", "./test-instr @@")
    target_dir: str = env("FUZZ_TARGET_DIR", ".")

    # --- Corpus ------------------------------------------------------------
    corpus_dir: str = env("FUZZ_CORPUS_DIR", "./corpus")
    # Where generated-but-not-yet-validated candidates go.
    staging_dir: str = env("FUZZ_STAGING_DIR", "./staging")
    # Validated, coverage-adding inputs (injected into the campaign).
    accepted_dir: str = env("FUZZ_ACCEPTED_DIR", "./accepted")
    # Scratch space for transient work (coverage replays, candidate batches).
    scratch_dir: str = env("FUZZ_SCRATCH_DIR", "")

    # --- Edge coverage (afl-showmap) ---------------------------------------
    showmap_bin: str = env("FUZZ_SHOWMAP", "afl-showmap")
    # Number of top seeds per call to feed the LLM.
    max_seed_samples: int = env_int("FUZZ_MAX_SEED_SAMPLES", 8)
    # Live campaign queue dir(s) (AFL -o .../main/queue). When set, their
    # inputs are merged into the agent's coverage snapshot, so a candidate is
    # only "accepted" if it beats everything the running campaign already has.
    live_queue_dirs: str = env("FUZZ_LIVE_QUEUE_DIRS", "")
    # Cap how many live-queue inputs are sampled per snapshot (newest first).
    live_queue_max: int = env_int("FUZZ_LIVE_QUEUE_MAX", 6000)

    # --- Function/line coverage --------------------------------------------
    # Optional gcov-instrumented build (directory containing a binary built
    # with `gcc --coverage`). Enables function/line coverage; "" disables.
    gcov_build_dir: str = env("FUZZ_GCOV_BUILD_DIR", "")
    # Command template for the gcov binary (defaults to target_cmd).
    gcov_target_cmd: str = env("FUZZ_GCOV_TARGET_CMD", "")
    # Directory containing digest.json from scripts/ossfuzz_coverage.py digest
    # (clang source-based coverage of a real-world OSS-Fuzz target). When set,
    # function-level coverage is read from it instead of/in addition to gcov.
    ossfuzz_report_dir: str = env("FUZZ_OSSFUZZ_REPORT_DIR", "")

    # --- Immediate function-level replay (directed verification) -----------
    # Host directory of the clang-coverage build (a libFuzzer binary with llvm
    # source-based coverage). Used to run candidates RIGHT NOW and confirm the
    # targeted dark function is actually reached before injecting anything.
    coverage_dir: str = env("FUZZ_COVERAGE_DIR", "")
    # Fuzzer binary name inside coverage_dir (mounted at /out).
    coverage_bin: str = env("FUZZ_COVERAGE_BIN", "")
    # Image providing a matching llvm-profdata/llvm-cov + coverage_helper
    # (the host LLVM is usually too old for the OSS-Fuzz profraw format).
    coverage_image: str = env("FUZZ_COVERAGE_IMAGE",
                              "gcr.io/oss-fuzz-base/base-runner")
    # Timeout (seconds) for one coverage run+digest.
    coverage_timeout: int = env_int("FUZZ_COVERAGE_TIMEOUT", 600)

    # --- Harness structure (structured-input generation) --------------------
    # Some harnesses start their input with a header of control fields (a mode
    # selector, flags, sizes) followed by the payload. Set the header size so
    # the agent can rewrite those control values deliberately (control_sweep),
    # once the LLM has read the harness source to learn the actual layout.
    harness_header_bytes: int = env_int("FUZZ_HARNESS_HEADER_BYTES", 0)
    # Control values to sweep (comma/space separated ints worth trying).
    harness_options: str = env("FUZZ_HARNESS_OPTIONS", "")
    # How many top seeds the sweep rewrites per call.
    harness_sweep_seeds: int = env_int("FUZZ_HARNESS_SWEEP_SEEDS", 6)
    # Which header field control_sweep edits by default: "offset:width".
    harness_control_field: str = env("FUZZ_HARNESS_CONTROL_FIELD", "0:4")
    # Full header field layout for describing the header to the LLM,
    # e.g. "0:4,4:4,8:4" (offset:width, comma-separated). Optional.
    harness_header_fields: str = env("FUZZ_HARNESS_HEADER_FIELDS", "")
    # Byte order of those header fields, "little" or "big". Getting this wrong
    # is silent and total: the target reads a completely different value than
    # the one you meant to set, so every control sweep tests nonsense.
    # Check how the harness decodes the field before trusting the default.
    harness_header_endian: str = env("FUZZ_HARNESS_HEADER_ENDIAN", "little")
    # How the agent turns a model's description of an input into bytes.
    # "raw" takes text/hex/base64 verbatim; other encoders build the framing
    # the harness expects. See agent/strategy/encoders.py.
    input_encoder: str = env("FUZZ_INPUT_ENCODER", "raw")
    # Path to the fuzz harness source. Given to the LLM so it can learn the
    # exact input format and scope dark-feature analysis to what this harness
    # can actually reach. The harness's own local #includes are followed too.
    harness_file: str = env("FUZZ_HARNESS_FILE", "")
    # Max bytes of harness + included helper sources to feed the LLM. Keep it
    # small enough that the generation request fits the provider's request-time
    # limit (free endpoints often time out at ~120s on large prompts).
    harness_context_bytes: int = env_int("FUZZ_HARNESS_CONTEXT_BYTES", 5000)

    # --- Symbol / entry-point heuristics (target-agnostic) ------------------
    # Comma-separated prefixes that identify the target's PUBLIC API symbols
    # (used to spot entry points in the function list). Empty = no prefix
    # heuristic: every function is treated as a potential entry point.
    # Examples: a project's C API prefix, e.g. "SSL_" (openssl), "av_" (ffmpeg).
    symbol_prefixes: str = env("FUZZ_SYMBOL_PREFIXES", "")
    # A subsystem at >= this line-coverage % counts as "driven" by the harness
    # (reachable, merely unfinished) rather than "untouched/out of scope".
    subsystem_driven_pct: float = env_float("FUZZ_SUBSYSTEM_DRIVEN_PCT", 1.0)
    # Optional directory of target source code given to the LLM.
    source_dir: str = env("FUZZ_SOURCE_DIR", "")

    # --- LLM (OpenAI-compatible) -------------------------------------------
    openai_api_key: str = env("OPENAI_API_KEY")
    openai_model: str = env("FUZZ_LLM_MODEL", "gpt-4o")
    openai_base_url: str = env("OPENAI_BASE_URL", "https://api.openai.com/v1")
    llm_temperature: float = env_float("FUZZ_LLM_TEMPERATURE", 0.8)
    # Ceiling on response tokens, and the floor for every call.
    llm_max_tokens: int = env_int("FUZZ_LLM_MAX_TOKENS", 4096)
    # Hidden reasoning tokens to budget for on top of the visible answer.
    # Reasoning models spend these from the SAME max_tokens allowance, so a
    # ceiling that only covers the answer yields an empty body with
    # finish_reason="length". Measure your model before lowering this.
    llm_reasoning_tokens: int = env_int("FUZZ_LLM_REASONING_TOKENS", 24000)
    # Per-request timeout (seconds). Long generation prompts on slow providers
    # can otherwise hang indefinitely.
    llm_timeout: float = env_float("FUZZ_LLM_TIMEOUT", 180)
    # Base backoff (seconds) between retries of transient provider failures
    # (5xx / Cloudflare 524 / rate limits). Retries wait backoff * attempt.
    llm_retry_backoff: float = env_float("FUZZ_LLM_RETRY_BACKOFF", 10)
    # Comma-separated fallback models tried when the primary model fails
    # (empty body / 4xx / 5xx). Provider availability is model-specific.
    llm_fallback_models: str = env("FUZZ_LLM_FALLBACK_MODELS", "")

    # --- Agent SDK (the Claude Code harness) --------------------------------
    # The SDK drives the Claude Code CLI, which speaks the Anthropic Messages
    # API. Any provider serving that wire format works; see llm/provider.py.
    #
    # "native": FUZZ_SDK_BASE_URL is an Anthropic-compatible endpoint (or
    #           empty for Anthropic itself).
    # "proxy":  FUZZ_SDK_BASE_URL is a translating gateway (LiteLLM) in front
    #           of an OpenAI-only provider.
    sdk_provider_mode: str = env("FUZZ_SDK_PROVIDER_MODE", "native")
    # Endpoint in Anthropic format. Left empty, provider.py derives one from
    # OPENAI_BASE_URL (<host>/v1 -> <host>/anthropic), which is how Moonshot,
    # among others, exposes it.
    sdk_base_url: str = env("FUZZ_SDK_BASE_URL", "")
    # Credential for that endpoint. Falls back to OPENAI_API_KEY so one key
    # serves both execution paths.
    sdk_api_key: str = env("FUZZ_SDK_API_KEY", "")
    # Model id. Falls back to FUZZ_LLM_MODEL.
    sdk_model: str = env("FUZZ_SDK_MODEL", "")
    # Cheaper model for subagents and the CLI's own housekeeping calls.
    sdk_small_model: str = env("FUZZ_SDK_SMALL_MODEL", "")
    # Response ceiling for the harness. 0 leaves the CLI's own default.
    sdk_max_output_tokens: int = env_int("FUZZ_SDK_MAX_OUTPUT_TOKENS", 0)
    # Explicit path to the `claude` binary, when it is not on PATH.
    sdk_cli_path: str = env("FUZZ_SDK_CLI_PATH", "")
    # Entry symbol of the fuzz harness, the root of the static call graph.
    harness_entry: str = env("FUZZ_HARNESS_ENTRY", "LLVMFuzzerTestOneInput")
    # Hard ceiling on agent turns in one SDK cycle.
    sdk_max_turns: int = env_int("FUZZ_SDK_MAX_TURNS", 40)
    # Whether the agent may read the target's source with Read/Grep/Glob.
    # Disabling it falls back to source supplied in the prompt.
    sdk_source_access: bool = env("FUZZ_SDK_SOURCE_ACCESS", "1") not in ("0", "", "false")

    # --- Generation ---------------------------------------------------------
    # Candidate seeds requested from the generator per cycle.
    gen_batch_size: int = env_int("FUZZ_GEN_BATCH_SIZE", 20)
    # Candidates requested per LLM CALL. The batch above is produced by
    # looping this many at a time.
    #
    # This is the knob that decides whether generation works at all. Asking
    # one call for a whole batch of base64 blobs needs more output tokens than
    # the response is allowed to contain, so the model is cut off mid-string
    # (unparseable) or — on a reasoning endpoint — spends its budget planning
    # and returns an empty body. Small asks succeed; large ones cannot.
    gen_per_call: int = env_int("FUZZ_GEN_PER_CALL", 2)
    # Max bytes of a GENERATED candidate. Deliberately far below
    # max_input_size: the agent's job is to supply a seed that reaches new
    # code, and AFL grows it from there. Every byte here costs ~1.4 base64
    # characters of output budget.
    gen_candidate_bytes: int = env_int("FUZZ_GEN_CANDIDATE_BYTES", 1024)
    # Wall-clock budget (seconds) for ONE generate_for_target call across all
    # of its chunked requests. Prevents a slow/degraded provider from stalling
    # an entire cycle on a single dark target.
    gen_budget_sec: float = env_float("FUZZ_GEN_BUDGET_SEC", 300)
    # Wall-clock budget for a SINGLE generation request inside that loop, so
    # one hung call cannot consume the whole per-target budget.
    gen_call_timeout_sec: float = env_float("FUZZ_GEN_CALL_TIMEOUT_SEC", 90)
    # Consecutive failed requests before generation gives up on a target.
    gen_max_failures: int = env_int("FUZZ_GEN_MAX_FAILURES", 3)
    # Max bytes for an input the agent will accept at all (from the corpus or
    # from generation).
    max_input_size: int = env_int("FUZZ_MAX_INPUT_SIZE", 4096)
    # Corpus seed preview in generation prompts: how many seeds and how many
    # bytes of each to show (escaped + base64). Kept small so prompts stay
    # within provider request-time limits.
    seed_preview_count: int = env_int("FUZZ_SEED_PREVIEW_COUNT", 4)
    seed_preview_bytes: int = env_int("FUZZ_SEED_PREVIEW_BYTES", 192)
    # Max bytes of uncovered-function source shown per target in generation
    # prompts (keeps requests small enough for slow providers).
    target_source_bytes: int = env_int("FUZZ_TARGET_SOURCE_BYTES", 3000)

    # --- Validation / execution safety --------------------------------------
    # Timeout (seconds) for a single target execution.
    exec_timeout: int = env_int("FUZZ_EXEC_TIMEOUT", 5)
    # Max candidate executions per validation round.
    validate_budget: int = env_int("FUZZ_VALIDATE_BUDGET", 200)

    # --- Plateau detection --------------------------------------------------
    plateau_cycles: int = env_int("FUZZ_PLATEAU_CYCLES", 3)
    # If fewer than this many new edges were accepted over the last
    # `plateau_cycles` cycles, we consider coverage to have plateaued.
    plateau_new_edges: int = env_int("FUZZ_PLATEAU_NEW_EDGES", 5)
    # If the campaign's coverage grew more than this percent since the previous
    # tick, the fuzzer is still making progress on its own: skip the agent this
    # tick and let AFL mutate. 0 disables the skip.
    skip_agent_growth_pct: float = env_float("FUZZ_SKIP_AGENT_GROWTH_PCT", 2.0)

    # --- Directed hunt ------------------------------------------------------
    # How many dark features the `hunt` tool tries before giving up, and how
    # many input-construction attempts per feature. Hunt stops early as soon as
    # one feature is unlocked (adds coverage).
    hunt_max_targets: int = env_int("FUZZ_HUNT_MAX_TARGETS", 4)
    hunt_attempts_per_target: int = env_int("FUZZ_HUNT_ATTEMPTS_PER_TARGET", 2)
    # Max candidate files replayed through the coverage build per immediate
    # function-level check (keeps the check fast).
    hunt_replay_max: int = env_int("FUZZ_HUNT_REPLAY_MAX", 12)
    # Wall-clock budget (seconds) for one `hunt` call. Each attempt costs a
    # coverage replay AND ~1 LLM call, so this bounds the tool's runtime.
    hunt_budget_sec: float = env_float("FUZZ_HUNT_BUDGET_SEC", 420)

    # --- Target selection ---------------------------------------------------
    # The coverage digest is fixed for a whole campaign, so a strictly ranked
    # candidate list hands every cycle the same #1 target and the agent
    # re-attacks what the last cycle already unlocked. Candidates are instead
    # drawn from the top of the ranking by weighted sampling, which keeps good
    # targets likely without making any one of them certain.
    # 0 disables the sampling and restores a strict ranking.
    target_sample: int = env_int("FUZZ_TARGET_SAMPLE", 1)
    # Pool to sample from, as a multiple of the number of targets returned.
    target_pool_factor: int = env_int("FUZZ_TARGET_POOL_FACTOR", 3)
    # Fixed RNG seed for reproducible selection. 0 = fresh each cycle.
    target_seed: int = env_int("FUZZ_TARGET_SEED", 0)

    # --- Cycle control ------------------------------------------------------
    # Max tool actions the agent may take per cycle.
    agent_max_steps: int = env_int("FUZZ_AGENT_MAX_STEPS", 15)
    # Wall-clock budget for one agent cycle. The router stops the graph once
    # this elapses so the cycle finalizes gracefully instead of being
    # SIGTERM/SIGKILL-killed by the driver's hard cap.
    cycle_budget_sec: float = env_float("FUZZ_CYCLE_BUDGET_SEC", 1000)

    # --- Persistent paths ---------------------------------------------------
    memory_path: str = env("FUZZ_MEMORY_PATH", "./agent_memory.json")
    report_path: str = env("FUZZ_REPORT_PATH", "./cycle_report.json")
    # Durable research notes written by the pre-campaign research step and
    # read back into every cycle's brief.
    research_path: str = env("FUZZ_RESEARCH_PATH", "./research_notes.json")
    # Max bytes of dark-source excerpts fed to the research LLM call.
    research_source_bytes: int = env_int("FUZZ_RESEARCH_SOURCE_BYTES", 9000)

    # --- Corpus minimization (coverage-preserving) -------------------------
    # Directory of the AFL/ASan build (mounted at /out in the container) used
    # for afl-cmin. Empty disables minimization.
    minimize_build_dir: str = env("FUZZ_MINIMIZE_BUILD_DIR", "")
    minimize_bin: str = env("FUZZ_MINIMIZE_BIN", "")
    minimize_image: str = env("FUZZ_MINIMIZE_IMAGE",
                              "gcr.io/oss-fuzz-base/base-runner")
    minimize_timeout: int = env_int("FUZZ_MINIMIZE_TIMEOUT", 1800)
    # Target input placeholder style for the cmin command ("@@" argv file).
    minimize_target_cmd: str = env("FUZZ_MINIMIZE_TARGET_CMD", "")
    # Skip minimization once the queue is already at/below this size.
    minimize_min_queue: int = env_int("FUZZ_MINIMIZE_MIN_QUEUE", 200)

    def ensure_dirs(self) -> None:
        """Create the directories a cycle writes into."""
        for d in (self.corpus_dir, self.staging_dir, self.accepted_dir):
            os.makedirs(d, exist_ok=True)
