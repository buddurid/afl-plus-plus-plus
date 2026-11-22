"""Offline smoke test: exercises mapper/generator prompt assembly and the
orchestrator cycle with a mocked LLM. No API key needed.

Run: python -m agent.tests.smoke_test
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from agent import config as C
from agent.core import analyze
from agent.core.edges import run_showmap
from agent.strategy.generation import generate_for_surface, generate_neighbors
from agent.strategy.types import Candidate
from agent.llm import extract_json
from agent.strategy.mapping import map_coverage, propose_surfaces
from agent.strategy.types import AttackSurface, Hypothesis
from agent.loop.memory import Memory
from agent.core import validate_candidates


class MockLLM:
    """Records prompts, returns canned JSON responses."""

    def __init__(self):
        self.prompts = []

    def chat_json(self, system: str, user: str, **kw):
        self.prompts.append(user)
        if "near_miss" in system:
            return {
                "covered_functionality": ["default switch branch"],
                "near_miss": [
                    {
                        "functions": ["main"],
                        "reasoning": "switch on buf[0] has '0' and '1' branches",
                        "hint": "input starting with byte '0' or '1'",
                    }
                ],
                "summary": "Only default branch reached.",
            }
        if "attack_surfaces" in system:
            return {
                "attack_surfaces": [
                    {
                        "name": "zero-branch",
                        "entry_point": "main",
                        "rationale": "case '0' never seen",
                        "input_description": "single byte '0'",
                    }
                ]
            }
        if "fuzzing input generator" in system:
            n = 2 if "UNREACHED" not in system else 2
            inputs = []
            for ch in ("0", "1"):
                inputs.append(
                    {
                        "reasoning": f"byte '{ch}' hits switch case",
                        "data_base64": base64.b64encode(ch.encode()).decode(),
                    }
                )
            return {"inputs": inputs}
        raise AssertionError("unexpected system prompt")


def main() -> int:
    work = "/tmp/opencode/fuzzagent_smoke"
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(f"{work}/corpus")

    C.CONFIG.target_cmd = "./test-instr"
    C.CONFIG.target_dir = "/home/buddurid/Desktop/projects/afl+++/AFLplusplus"
    C.CONFIG.corpus_dir = f"{work}/corpus"
    C.CONFIG.staging_dir = f"{work}/staging"
    C.CONFIG.accepted_dir = f"{work}/accepted"
    os.makedirs(C.CONFIG.staging_dir, exist_ok=True)
    os.makedirs(C.CONFIG.accepted_dir, exist_ok=True)
    C.CONFIG.memory_path = f"{work}/memory.json"
    C.CONFIG.report_path = f"{work}/report.json"

    with open(f"{work}/corpus/seedA", "wb") as fh:
        fh.write(b"A")

    llm = MockLLM()
    mem = Memory(C.CONFIG.memory_path)

    # --- cycle 1: neighbor mode ---
    snap = analyze()
    assert snap.seeds and snap.num_edges > 0, "coverage analysis failed"
    mapping = map_coverage(llm, snap)
    assert mapping["near_miss"], "mapper returned no hypotheses"
    hyps = [Hypothesis(**h) for h in mapping["near_miss"]]
    cands = generate_neighbors(llm, snap, hyps)
    assert cands, "generator produced nothing"
    accepted, verdicts, known = validate_candidates(cands, set(snap.all_edges))
    assert accepted, "validator accepted nothing (expected '1' or '0' to add edges)"
    for path, _ in accepted:
        dest = os.path.join(C.CONFIG.accepted_dir, os.path.basename(path))
        shutil.move(path, dest)
    mem.record_cycle("neighbor", len(cands), len(accepted),
                     len(known) - snap.num_edges, len(known), "smoke")
    print(f"cycle 1: accepted={len(accepted)} edges {snap.num_edges}->{len(known)}")

    # --- cycle 2: another neighbor cycle ---
    snap2 = analyze()
    cands2 = generate_neighbors(llm, snap2, hyps)
    accepted2, _, known2 = validate_candidates(cands2, set(snap2.all_edges))
    mem.record_cycle("neighbor", len(cands2), len(accepted2),
                     len(known2) - snap2.num_edges, len(known2), "smoke")
    print(f"cycle 2: accepted={len(accepted2)} edges {snap2.num_edges}->{len(known2)}")

    # --- force plateau check ---
    for _ in range(C.CONFIG.plateau_cycles):
        mem.record_cycle("neighbor", 2, 0, 0, len(known2), "simulated plateau")
    assert mem.is_plateaued(), "plateau detection failed"

    surfaces = propose_surfaces(llm, snap2, mem.summary())
    assert surfaces, "surface proposal failed"
    scands = generate_for_surface(llm, snap2, surfaces)
    assert scands, "surface generation failed"
    sacc, _, sknown = validate_candidates(scands, set(snap2.all_edges))
    mem.record_cycle("surface", len(scands), len(sacc),
                     len(sknown) - snap2.num_edges, len(sknown), "smoke")
    print(f"surface cycle: accepted={len(sacc)} edges {snap2.num_edges}->{len(known)}")

    print("\nllm prompts captured:", len(llm.prompts))
    print("memory file:", json.dumps(json.load(open(C.CONFIG.memory_path)), indent=1)[:400])
    print("\nSMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
