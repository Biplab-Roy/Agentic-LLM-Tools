from typing import Any, Callable, Dict
import json

class ToolError(Exception):
    pass

class Tool:
    def __init__(self, name: str, fn: Callable[..., Dict[str, Any]]):
        self.name = name
        self.fn = fn

    def run(self, args: Dict[str, Any]) -> Dict[str, Any]:
        try:
            return self.fn(**args)
        except Exception as e:
            raise ToolError(str(e)) from e

def parse_steps(text: str):
    """Parse a planner reply and return steps list.

    Expects a JSON object with a top-level `steps` list: [{"tool": str, "args": {...}}]
    """
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError("planner output is not valid JSON") from e
    steps = payload.get("steps")
    if not isinstance(steps, list):
        raise ValueError("planner output missing 'steps' list")
    for s in steps:
        if "tool" not in s or "args" not in s:
            raise ValueError("each step must contain 'tool' and 'args'")
    return steps
