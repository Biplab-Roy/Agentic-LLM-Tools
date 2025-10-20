import pytest

from agent.llm import MockLLM
from agent.tools import Tool
from agent.agent import SimpleAgent


def test_parse_error_returns_structured_failure():
    # LLM returns invalid JSON
    llm = MockLLM(responses={"Do nothing": "not-a-json"})
    tools = {"noop": Tool("noop", lambda **k: {"ok": True})}
    agent = SimpleAgent(llm, tools)
    out = agent.run("Do nothing")
    assert out["success"] is False
    assert out["error"] == "parse_error"


def test_successful_tool_execution():
    # The planner returns a valid step that calls 'echo' tool
    reply = '{"steps": [{"tool": "echo", "args": {"text": "hello"}}]}'
    llm = MockLLM(responses={"Greet": reply})

    def echo(text: str = ""):
        return {"ok": True, "result": text, "stop": True}

    tools = {"echo": Tool("echo", lambda text="": echo(text=text))}
    agent = SimpleAgent(llm, tools)
    out = agent.run("Greet")
    assert out["success"] is True
    # ensure trace contains the echo result
    traces = out["memory"]["trace"]
    assert any(t.get("result", {}).get("result") == "hello" for t in traces)
