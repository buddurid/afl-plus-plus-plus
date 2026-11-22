"""LLM-guided fuzzing orchestrator.

A long-running AFL++ campaign pairs with an agent that wakes periodically,
works out which of the target's behaviours the campaign never triggers, and
builds inputs that reach them.

Layers, bottom up — each only depends on the ones above it in this list:

    config      every tunable, read from the environment
    utils       docker, hashing, scratch dirs
    core        deterministic ground truth: run the target, measure coverage,
                validate candidates. Calls no LLM.
    analysis    deterministic interpretation: which subsystems are dark, what
                their source says, what the harness's input format is
    llm         the hardened provider client
    strategy    LLM-backed proposals: research, mapping, generation
    loop        the cycle that drives all of the above, and its memory
    cli         entry points

The target is described entirely by agent/.env; nothing in the code is
specific to a project.
"""

__version__ = "0.2.0"
