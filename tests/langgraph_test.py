"""Offline test of the LangGraph workflow (fake ChatOpenAI, real target execs).

Run: .venv/bin/python -m agent.tests.langgraph_test
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from langchain_core.messages import AIMessage, AIMessageChunk

from agent import config as C
from agent.loop import graph as g


class FakeChatModel:
    """Duck-types the subset of ChatOpenAI the graph uses:
    bind_tools() -> invoke(messages) -> AIMessage(content="", tool_calls=[...])
    bind(response_format=...) -> invoke(...) -> AIMessage(content=JSON)
    """

    def __init__(self):
        self.turn = 0
        self.bound_tools = None

    def bind_tools(self, tools, **kw):
        self.bound_tools = [t["function"]["name"] for t in tools]
        return self

    def bind(self, **kw):
        return self

    def invoke(self, messages, **kw):
        sys_text = str(messages[0].content) if messages else ""
        # analysis-tool path (chat_json shim): system prompt is a tool's prompt
        if "near_miss" in sys_text:
            return AIMessage(content=json.dumps({
                "near_miss": [{"functions": ["main"], "reasoning": "switch",
                                "hint": "byte '1' or '0' at offset 0"}],
                "summary": "default branch only"}))
        if "attack_surfaces" in sys_text:
            return AIMessage(content=json.dumps({"attack_surfaces": [
                {"name": "one-byte", "entry_point": "main",
                 "rationale": "r", "input_description": "byte 0/1"}]}))
        if "fuzzing input generator" in sys_text:
            data = b"0" if "UNREACHED" in sys_text else b"1"
            return AIMessage(content=json.dumps({"inputs": [
                {"reasoning": "branch",
                 "data_base64": base64.b64encode(data).decode()}]}))

        # agent-node path: scripted tool-call decisions
        self.turn += 1
        script = [
            # 1: talk without tools -> nudge loop back to agent
            AIMessage(content="Thinking..."),
            # 2: coverage
            AIMessage(content="", tool_calls=[{"name": "get_corpus_coverage", "args": {}, "id": "t1"}]),
            # 3: map
            AIMessage(content="", tool_calls=[{"name": "map_coverage_to_functionality", "args": {}, "id": "t2"}]),
            # 4: generate
            AIMessage(content="", tool_calls=[{"name": "generate_inputs", "args": {"strategy": "neighbor"}, "id": "t3"}]),
            # 5: validate
            AIMessage(content="", tool_calls=[{"name": "validate_candidates", "args": {}, "id": "t4"}]),
            # 6: pivot to surface
            AIMessage(content="", tool_calls=[{"name": "propose_new_attack_surfaces", "args": {}, "id": "t5"}]),
            AIMessage(content="", tool_calls=[{"name": "generate_inputs", "args": {"strategy": "surface"}, "id": "t6"}]),
            AIMessage(content="", tool_calls=[{"name": "validate_candidates", "args": {}, "id": "t7"}]),
            # 7: finalize -> END
            AIMessage(content="", tool_calls=[{"name": "finalize_cycle", "args": {"summary": "lg smoke"}, "id": "t8"}]),
        ]
        if self.turn <= len(script):
            return script[self.turn - 1]
        return AIMessage(content="", tool_calls=[{"name": "finalize_cycle",
                                      "args": {"summary": "script exhausted"}, "id": "tz"}])


def main() -> int:
    os.environ["FUZZ_TARGET_CMD"] = "./test-instr"
    os.environ["FUZZ_TARGET_DIR"] = "/home/buddurid/Desktop/projects/afl+++/AFLplusplus"
    work = "/tmp/opencode/fuzzagent_lg"
    os.environ["FUZZ_STAGING_DIR"] = f"{work}/staging"
    os.environ["FUZZ_ACCEPTED_DIR"] = f"{work}/accepted"
    os.environ["FUZZ_CORPUS_DIR"] = f"{work}/corpus"
    os.environ["FUZZ_MEMORY_PATH"] = f"{work}/memory.json"
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(f"{work}/corpus")

    import agent.config as _cfg
    C.CONFIG.staging_dir = _cfg.CONFIG.staging_dir = f"{work}/staging"
    C.CONFIG.accepted_dir = _cfg.CONFIG.accepted_dir = f"{work}/accepted"
    C.CONFIG.target_cmd = "./test-instr"
    C.CONFIG.target_dir = "/home/buddurid/Desktop/projects/afl+++/AFLplusplus"
    C.CONFIG.corpus_dir = f"{work}/corpus"
    C.CONFIG.memory_path = f"{work}/memory.json"

    with open(f"{work}/corpus/seedA", "wb") as fh:
        fh.write(b"A")

    fake = FakeChatModel()
    from agent.loop.memory import Memory
    mem = Memory(C.CONFIG.memory_path)

    report = g.run_langgraph_cycle(mem, _llm_override=fake)

    print(json.dumps(report, indent=1, default=str)[:1500])
    assert report["mode"] == "langgraph"
    assert not report["forced_finalize"]
    assert report["accepted"] >= 1 and report["new_edges"] >= 1
    tools = [t["tool"] for t in report["tool_trace"]]
    assert tools[0] == "get_corpus_coverage", tools
    assert "validate_candidates" in tools and tools[-1] == "finalize_cycle"
    assert "propose_new_attack_surfaces" in tools, "no surface pivot"
    assert report["steps"] == len(tools)

    n_acc = len([f for f in os.listdir(C.CONFIG.accepted_dir) if f.startswith("gen_")])
    assert n_acc >= 1, "accepted dir empty"
    last_cycle = json.load(open(C.CONFIG.memory_path))["cycles"][-1]
    assert last_cycle["mode"] == "langgraph"
    print(f"\nLANGGRAPH TEST PASSED — {n_acc} input(s) accepted, +{report['new_edges']} edges")
    return 0


if __name__ == "__main__":
    sys.exit(main())
