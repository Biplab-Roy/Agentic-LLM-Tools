# Agentic AI

A technical reference and practical guide to building, testing, and deploying agentic AI systems — systems that combine large language models (LLMs) with programmatic control, tool integrations, memory and orchestration to achieve multi-step goals autonomously.

## Table of contents

- Overview
- Motivation and use-cases
- Key concepts and terminology
- High-level architecture
- Agent control loop (detailed)
- Prompt engineering and tool contracts
- Example implementations (Python + TypeScript patterns)
- API / contract (inputs, outputs, error modes)
- Edge cases and mitigation
- Testing and quality gates
- Observability, metrics and monitoring
- Deployment and security
- Performance and cost engineering
- Next steps and references

## Overview

Agentic AI refers to systems that wrap an LLM with code to perform multi-step tasks. The code provides orchestration (planning, retrying, tool usage), state management (memory, context windows), grounding (toolbox, validators), and safety (policy checks, sandboxing). The README documents a practical, engineering-focused blueprint for implementing such systems.

## Motivation and use-cases

- Automating complex workflows (customer support triage, developer assistants, data extraction pipelines).
- Task decomposition and orchestration across tools (APIs, databases, shell, web automation).
- Long-running or multi-turn actions where planning, memory, and external side-effects are required.

## Key concepts and terminology

- Agent: A software artifact that accepts a goal and manages a plan of actions (queries to LLM and tool calls) to achieve that goal.
- Planner: Component that generates high-level steps from a goal.
- Executor: Runs steps and calls tools (APIs, database, shell, SDKs).
- Memory: Persistent or ephemeral storage (short-term context, long-term vector DB) used to store facts, observations, or traces.
- Tool / Skill: Deterministic function or API the agent can call with a strict contract and typed IO.
- Observation: The result returned by a tool call or environment after an action.
- Loop / Episode: A single goal's lifecycle from input to success/failure.

## High-level architecture

Typical components:

1. LLM Client: interface to a model provider (abstracted so models can be swapped).
2. Planner: prompt templates + few-shot examples producing a plan (list of actions).
3. Dispatcher/Executor: validates actions, schedules tool calls, handles concurrency and retries.
4. Tools/Adapters: small wrappers around external systems (HTTP APIs, DBs, shell) with typed contracts and sanitizers.
5. Memory Store: short-term (in-memory) and long-term (vector DB + metadata) stores.
6. Safety/Policy Layer: filters and validators to abort dangerous actions.
7. Observability: metrics, traces, event logs for each step.

Dataflow (simplified): Goal -> Planner (LLM) -> Plan (sequence) -> Executor -> Tool calls -> Observations -> Memory update -> Re-plan/finish

## Agent control loop (detailed)

Below is a canonical synchronous control loop; production systems often add async scheduling, concurrency, and persistent agents.

Pseudocode (canonical):

```text
function run_agent(goal, context):
	state = init_state(goal, context)
	while not state.is_terminal():
		prompt = render_planner_prompt(state)
		plan = llm_client.call(prompt)
		actions = parse_plan(plan)
		for action in actions:
			if safety_layer.rejects(action):
				state.mark_failed('safety')
				break
			validated = schema_validate(action)
			result = executor.execute(validated)
			state.record(action, result)
			memory.store_observation(action, result)
			if result.requires_replan:
				break
	return state.finalize()
```

Key implementation details:

- Use deterministic tool contracts (JSON schema) so LLM outputs are validated before execution.
- Keep the prompt windows minimal: only surface the necessary context and a concise tool spec.
- Limit step length and number of iterations (max steps) to prevent runaway loops.
- Track provenance: for each action record planner prompt, model response, parsed action, and tool result.

## Prompt engineering and tool contracts

Design prompts around a small, clearly typed tool interface. Always follow a template with:

1. Short system instruction (goal and constraints).
2. Tool definitions (name, inputs, outputs, example calls and results).
3. Few-shot examples mapping goal -> plan -> actions.
4. Current memory/context snapshot (concise).
5. Explicit output format (JSON schema) and post-processing instructions.

Example tool spec in prompts:

```text
TOOLS:
- call_api: POST /search {query: str} -> {results: [{title:str, url:str}]}
- write_db: insert_user({id:int, email:str}) -> {ok:bool, id:int}

Please return exactly valid JSON with keys: steps: [{tool: <name>, args: <object>}]
```

Use a JSON schema to validate the LLM output and fail-safe if parsing fails.

## Example implementations

The code below is framework-agnostic minimal examples to demonstrate patterns.

### Python: minimal agent loop (conceptual)

```python
from typing import List, Dict, Any

class LLMClient:
		def call(self, prompt: str) -> str:
				# Abstract: integrate with OpenAI, Anthropic, or local models
				raise NotImplementedError

class Tool:
		def __init__(self, name: str, func):
				self.name = name
				self.func = func

		def run(self, args: Dict[str, Any]) -> Dict[str, Any]:
				return self.func(**args)

def parse_json_steps(text: str) -> List[Dict[str, Any]]:
		import json
		payload = json.loads(text)
		return payload.get('steps', [])

def run_agent(goal: str, llm: LLMClient, tools: Dict[str, Tool], memory: Dict[str, Any]):
		max_iters = 6
		for _ in range(max_iters):
				prompt = f"Goal: {goal}\nMemory: {memory}\nReturn JSON steps"
				reply = llm.call(prompt)
				steps = parse_json_steps(reply)
				if not steps:
						break
				for step in steps:
						tool = tools.get(step['tool'])
						args = step.get('args', {})
						result = tool.run(args)
						memory.setdefault('trace', []).append({'step': step, 'result': result})
						if result.get('stop'):
								return memory
		return memory
```

Notes: replace `LLMClient.call` with a real API client. Always wrap JSON parsing in try/except and validate against a schema.

### TypeScript: typed tool pattern (conceptual)

```ts
type ToolFn = (args: Record<string, any>) => Promise<Record<string, any>>;

class Agent {
	llm: any; // abstract llm client
	tools: Record<string, ToolFn>;
	memory: any;

	constructor(llm: any, tools: Record<string, ToolFn>) {
		this.llm = llm; this.tools = tools; this.memory = {};
	}

	async run(goal: string) {
		for (let i = 0; i < 6; i++) {
			const prompt = `Goal: ${goal}\nMemory: ${JSON.stringify(this.memory)}`;
			const reply = await this.llm.call(prompt);
			const steps = JSON.parse(reply).steps as Array<any>;
			for (const s of steps) {
				const fn = this.tools[s.tool];
				const res = await fn(s.args || {});
				(this.memory.trace ||= []).push({s, res});
				if (res?.stop) return this.memory;
			}
		}
		return this.memory;
	}
}
```

## API / contract

Define a minimal agent contract for programmatic integrations.

Inputs:

- goal: string (clear user intent)
- context: optional dict (metadata, user identity, constraints)
- max_steps: int

Outputs:

- success: bool
- artifacts: JSON object (structured results)
- trace: list of steps with planner prompt, model reply, parsed action, tool result, timestamps

Error modes:

- parse_error: model output can't be parsed or validated
- safety_reject: action blocked by policy
- tool_error: tool call failed (with HTTP status or exception)
- max_steps_exceeded: loop limit reached

Handle each error deterministically: do not attempt destructive actions after repeated parse_errors; surface structured error to the caller.

## Edge cases and mitigation

1. Hallucination / invalid tool calls
	 - Mitigate by strict schema validation, type checking, and a sandbox layer that rejects ambiguous calls.
2. Infinite loops / runaway planning
	 - Enforce max_steps, track visited states, and use a watchdog timer.
3. Stale memory or drift
	 - Version memory entries; store timestamps and confidence scores; periodically refresh critical facts.
4. Partial failures and inconsistent state
	 - Use transactional patterns where possible (two-phase commit or outranking compensating actions).
5. Sensitive operations (deletes, financial charges)
	 - Require offline human approval or cryptographic attestation before executing.

## Testing and quality gates

- Unit tests: test each tool wrapper, schema validation, prompt renderer, and small planner functions.
- Integration tests: run the agent against mocked LLM responses and mocked tools to validate full episodes.
- Contract tests: validate that each tool adheres to its input/output schema using automated fakes.
- Property-based tests: fuzz planner outputs to assert the executor correctly rejects malformed actions.

Example pytest pattern (conceptual):

```python
def test_agent_handles_parse_error(monkeypatch):
		class FakeLLM:
				def call(self, prompt):
						return 'not-json'
		tools = {'noop': Tool('noop', lambda **k: {'ok': True})}
		mem = run_agent('do nothing', FakeLLM(), tools, {})
		assert 'trace' in mem
```

## Observability, metrics and monitoring

Instrument and export these core metrics:

- request_count, success_count, failure_count
- steps_per_episode (distribution)
- plan_parse_errors, tool_errors
- latency: planner_latency, executor_latency, tool_latency

Log structured traces (JSON) for each episode: include planner prompt, LLM reply, parsed actions, tool calls and results. Send high-volume traces to sampling collectors and metrics to Prometheus or a managed metrics service.

## Deployment and security

- Secrets: store API keys in a secret manager (Vault, AWS Secrets Manager). Limit scope and rotate regularly.
- Sandbox tools that can run arbitrary code. Prefer RPC-based adapters that run in isolated containers with strict resource limits.
- Rate limits: enforce both caller-level and tool-level rate limits to prevent abuse and cost surprises.
- Data governance: redact or encrypt PII before sending to third-party LLM providers if required by policy.

## Performance and cost engineering

- Cache planner responses for repeated goals with identical context.
- Use smaller, cheaper models for deterministic tasks (validation, short planning) and reserve large models for open-ended planning.
- Batch tool calls when possible and safe to reduce roundtrips.

## Next steps and recommended experiments

1. Add a typed tool schema system using JSON Schema or protobufs and generate prompt fragments automatically.
2. Integrate a vector DB for long-term memory (e.g., Milvus, Pinecone, Weaviate) and add memory retrieval with similarity search.
3. Implement a policy engine that evaluates actions pre-execution with ML + rules.
4. Build an observability dashboard for episode traces and aggregated metrics.

## Appendix: sample prompt template

```text
SYSTEM: You are an assistant that plans steps to achieve a user goal. Only use the tools listed. If you cannot proceed, return an empty steps array.

TOOLS:
- search_web(query:string) -> {results:[{title:string,url:string}]}
- write_db(record:object) -> {ok:bool, id:int}

CONSTRAINTS:
- Max steps = 6
- Do not attempt financial transactions

EXAMPLE:
Goal: Create a short summary about X.
Response: {"steps": [{"tool": "search_web", "args": {"query": "X summary"}}]}

Now plan steps for the Goal below. Return exactly valid JSON with `steps`.

Goal: {{goal}}
Context: {{context}}
```

## Completion summary

This README defines the Agentic AI design, a canonical control loop, typed tool patterns, concrete examples in Python and TypeScript, testing guidance, and operational considerations. It is intentionally framework-agnostic and focuses on engineering patterns you can adapt to your platform.
