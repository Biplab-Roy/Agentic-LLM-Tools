from typing import Any

class MockLLM:
    """A tiny mocked LLM client used for tests and examples.

    The `call` method returns pre-configured responses based on the prompt
    to simulate planner outputs.
    """

    def __init__(self, responses: dict | None = None):
        # responses: simple mapping from a substring -> reply string
        self.responses = responses or {}

    def call(self, prompt: str) -> str:
        for key, resp in self.responses.items():
            if key in prompt:
                return resp
        # default: return an empty steps array
        return '{"steps": []}'
