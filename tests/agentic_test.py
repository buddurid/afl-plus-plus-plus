"""Offline test for the agentic ReAct loop (mocked LLM, real target execs).

Run: python -m agent.tests.agentic_test
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from agent import config as C
from agent.loop import react as agent_loop


class FakeToolCall:
    def __init__(self, cid, name, args):
        self.id = cid
        self.function = types.SimpleNamespace(name=name, arguments=json.dumps(args))


class FakeMessage:
    def __init__(self, tool_calls=None, content=""):
        self.tool_calls = tool_calls
        self.content = content


class FakeResponse:
    def __init__(self, message):
        self.choices = [types.SimpleNamespace(message=message)]


class ScriptedAgenticLLM:
    """Plays the agent role: coverage -> map -> generate -> validate ->
    validate-again (empty, should error gracefully) -> generate surface ->
    validate -> finalize. Includes one 'chat without tool call' turn to test
    the nudge path."""

    def __init__(self):
        self.turn = 0
        self.chat_json_calls = []

    # ---- chat_json: used inside mapper/generator tools ----
    def chat_json(self, system, user, **kw):
        self.chat_json_calls.append(system[:40])
        if "near_miss" in system:
            return {"near_miss": [
                {"functions": ["main"], "reasoning": "switch branches",
                 "hint": "byte '1' or '0' at offset 0"}],
                "summary": "default branch only"}
        if "attack_surfaces" in system:
            return {"attack_surfaces": [
                {"name": "one-byte", "entry_point": "main",
                 "rationale": "case branches", "input_description": "single byte 0/1"}]}
        if "fuzzing input generator" in system:
            strategy = "surface" if "UNREACHED" in system else "neighbor"
            data = b"1" if strategy == "neighbor" else b"0"
            import base64
            return {"inputs": [
                {"reasoning": "branch", "data_base64": base64.b64encode(data).decode()},
                {"reasoning": "branch", "data_base64": base64.b64encode(data).decode()},
            ]}
        raise AssertionError("unexpected chat_json")

    # ---- raw_chat: the agent loop itself ----
    def raw_chat(self, messages, tools=None, **kw):
        self.turn += 1
        script = [
            # turn 1: chat without tools -> nudge path
            FakeMessage(content="Let me think..."),
            # turn 2: ground truth
            FakeMessage([FakeToolCall("c1", "get_corpus_coverage", {})]),
            # turn 3: map
            FakeMessage([FakeToolCall("c2", "map_coverage_to_functionality", {})]),
            # turn 4: generate neighbor
            FakeMessage([FakeToolCall("c3", "generate_inputs", {"strategy": "neighbor"})]),
            # turn 5: validate
            FakeMessage([FakeToolCall("c4", "validate_candidates", {})]),
            # turn 6: validate again with nothing staged -> graceful error
            FakeMessage([FakeToolCall("c5", "validate_candidates", {})]),
            # turn 7: unknown tool -> graceful error
            FakeMessage([FakeToolCall("c6", "do_something_banned", {})]),
            # turn 8: propose surfaces (adaptive pivot)
            FakeMessage([FakeToolCall("c7", "propose_new_attack_surfaces", {})]),
            # turn 9: generate surface
            FakeMessage([FakeToolCall("c8", "generate_inputs", {"strategy": "surface"})]),
            # turn 10: validate
            FakeMessage([FakeToolCall("c9", "validate_candidates", {})]),
            # turn 11: finalize
            FakeMessage([FakeToolCall("c10", "finalize_cycle", {"summary": "agentic smoke"})]),
        ]
        if self.turn <= len(script):
            return FakeResponse(script[self.turn - 1])
        raise AssertionError("agent did not finalize; script exhausted")


def main() -> int:
    work = "/tmp/opencode/fuzzagent_agentic"
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(f"{work}/corpus")
    os.makedirs(C.CONFIG.staging_dir, exist_ok=True)
    os.makedirs(C.CONFIG.accepted_dir, exist_ok=True)

    C.CONFIG.target_cmd = "./test-instr"
    C.CONFIG.target_dir = "/home/buddurid/Desktop/projects/afl+++/AFLplusplus"
    C.CONFIG.agent_max_steps = 20  # script needs 11 turns; .env may set 10
    C.CONFIG.corpus_dir = f"{work}/corpus"
    C.CONFIG.staging_dir = f"{work}/staging"
    C.CONFIG.accepted_dir = f"{work}/accepted"
    C.CONFIG.memory_path = f"{work}/memory.json"

    with open(f"{work}/corpus/seedA", "wb") as fh:
        fh.write(b"A")

    llm = ScriptedAgenticLLM()
    from agent.loop.memory import Memory
    mem = Memory(C.CONFIG.memory_path)

    report = agent_loop.run_agentic_cycle(llm, mem)

    print(json.dumps(report, indent=1, default=str))
    assert report["mode"] == "agentic"
    assert not report["forced_finalize"], "agent should finalize on its own"
    assert report["accepted"] >= 1, "no candidates accepted"
    assert report["new_edges"] >= 1, "no new edges found"
    tools_used = [t["tool"] for t in report["tool_trace"]]
    assert tools_used[0] == "get_corpus_coverage"
    assert "validate_candidates" in tools_used
    assert tools_used[-1] == "finalize_cycle"
    assert any(t["tool"] == "generate_inputs" and t["args"].get("strategy") == "surface"
               for t in report["tool_trace"]), "agent never pivoted to surface mode"

    accepted_dir = C.CONFIG.accepted_dir
    n_accepted = len([f for f in os.listdir(accepted_dir) if f.startswith("gen_")])
    assert n_accepted >= 1, "accepted dir empty after finalize"

    mem_data = json.load(open(C.CONFIG.memory_path))
    assert mem_data["cycles"] and mem_data["cycles"][-1]["mode"] == "agentic"

    print("\nAGENTIC TEST PASSED —", n_accepted, "inputs in accepted/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
