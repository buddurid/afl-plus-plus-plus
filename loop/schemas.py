"""The tool schemas the model sees.

Kept apart from the implementations so the wire contract — names, parameters
and the descriptions the model reasons over — can be read and reviewed on its
own. `TOOL_IMPLS` in `tools.py` maps each name here to the function that runs
it; the two must stay in step.
"""

from __future__ import annotations

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_corpus_coverage",
            "description": (
                "Run every corpus seed through afl-showmap and snapshot current "
                "edge coverage. Always start the cycle with this."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "map_coverage_to_functionality",
            "description": (
                "Analyze which functionality is covered and identify near-miss "
                "code (close but unreached). Produces hypotheses for neighbor-mode "
                "generation."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "propose_new_attack_surfaces",
            "description": (
                "Propose wholly NEW input classes / attack surfaces, for when "
                "coverage has plateaued and mutations of existing seeds are futile."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_inputs",
            "description": (
                "Generate candidate inputs. strategy='neighbor' mutates existing "
                "seeds toward near-miss hypotheses (needs map_coverage first). "
                "strategy='surface' creates inputs for new attack surfaces "
                "(needs propose_new_attack_surfaces first)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "strategy": {
                        "type": "string",
                        "enum": ["neighbor", "surface"],
                        "description": "Generation strategy to use",
                    }
                },
                "required": ["strategy"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "hunt",
            "description": (
                "DIRECTED hunt (preferred): pick unreached in-scope features, "
                "construct an input that reaches each one, validate against the "
                "live campaign, and STOP as soon as a feature is unlocked. Loops "
                "over several dark features automatically. Use this instead of "
                "guessy generate_inputs when you want to reach specific dark code."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "max_targets": {
                        "type": "integer",
                        "description": "how many dark features to try (default "
                                       "from config)",
                    },
                    "attempts_per_target": {
                        "type": "integer",
                        "description": "input-construction attempts per feature",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "validate_candidates",
            "description": (
                "Replay staged candidates through the target and keep only "
                "inputs that add new coverage. Call after generate_inputs/"
                "control_sweep; call again if you generate more."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "control_sweep",
            "description": (
                "Deterministically rewrite a harness HEADER control field on "
                "existing seeds, keeping their body valid. Use this to switch ON "
                "features gated behind a header field — things byte mutation "
                "almost never sets coherently. Optionally pass option_values; "
                "otherwise the configured defaults are swept."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "option_values": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "control-field values to write",
                    },
                    "offset": {"type": "integer",
                               "description": "header offset (default 0)"},
                    "width": {"type": "integer",
                              "description": "field width in bytes (default 4)"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finalize_cycle",
            "description": (
                "Record the cycle's results in long-term memory and end the "
                "cycle. You MUST call this exactly once when done."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "One-paragraph summary of what was tried and found",
                    }
                },
                "required": ["summary"],
            },
        },
    },
]
