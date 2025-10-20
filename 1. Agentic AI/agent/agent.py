from typing import Dict, Any
from .llm import MockLLM
from .tools import Tool, parse_steps, ToolError
import time


class SafetyError(Exception):
    pass


class SimpleAgent:
    """A minimal agent demonstrating the control loop.

    It expects an llm client with `call(prompt)->str` and a dict of Tool objects.
    """

    def __init__(self, llm: MockLLM, tools: Dict[str, Tool], max_steps: int = 6):
        self.llm = llm
        self.tools = tools
        self.max_steps = max_steps

    def _safety_check(self, step: Dict[str, Any]) -> None:
        # Very small example: reject any tool named 'danger'
        if step.get("tool") == "danger":
            raise SafetyError("dangerous tool blocked by policy")

    def run(self, goal: str, context: Dict[str, Any] | None = None) -> Dict[str, Any]:
        context = context or {}
        memory: Dict[str, Any] = {"goal": goal, "trace": []}
        for iteration in range(self.max_steps):
            prompt = f"Goal: {goal}\nContext: {context}\nMemory: {memory}\nReturn JSON steps"
            start = time.time()
            reply = self.llm.call(prompt)
            planner_latency = time.time() - start
            try:
                steps = parse_steps(reply)
            except Exception as e:
                memory["trace"].append({"stage": "parse_error", "error": str(e), "reply": reply})
                return {"success": False, "error": "parse_error", "memory": memory}

            for s in steps:
                try:
                    self._safety_check(s)
                    tool = self.tools.get(s["tool"])
                    if tool is None:
                        raise ToolError(f"unknown tool: {s.get('tool')}")
                    tstart = time.time()
                    res = tool.run(s.get("args", {}))
                    tlat = time.time() - tstart
                    memory["trace"].append({"step": s, "result": res, "tool_latency": tlat, "planner_latency": planner_latency})
                    # simple success signal
                    if res.get("stop"):
                        return {"success": True, "memory": memory}
                except SafetyError as se:
                    memory["trace"].append({"stage": "safety_reject", "error": str(se), "step": s})
                    return {"success": False, "error": "safety_reject", "memory": memory}
                except ToolError as te:
                    memory["trace"].append({"stage": "tool_error", "error": str(te), "step": s})
                    return {"success": False, "error": "tool_error", "memory": memory}

        return {"success": False, "error": "max_steps_exceeded", "memory": memory}
