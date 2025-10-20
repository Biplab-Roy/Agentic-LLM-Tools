# Development README

This small reference includes a minimal Python agent, a mocked LLM, simple tools, and pytest tests.

Setup (create a venv and install test deps):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run tests:

```bash
pytest -q
```

Files added

- `agent/` - minimal package with `llm.py`, `tools.py`, and `agent.py`
- `tests/` - pytest tests for parse error and a successful run
- `pyproject.toml`, `requirements.txt` - packaging and deps
