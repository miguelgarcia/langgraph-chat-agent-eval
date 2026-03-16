# LangGraph Agent Evaluation Framework — Spec

## Overview

A pytest-based evaluation framework for testing LangGraph agents end-to-end. It drives multi-turn conversations against a compiled `StateGraph`, mocks tool responses deterministically, and uses an LLM-as-judge to assess step completion and response quality.

**Design goals:**
- Real LLM calls (tests prompt quality and tool selection)
- Deterministic tool responses (no live API calls)
- Multi-turn support (evaluator simulates a user when the agent needs clarification)
- Quantitative metrics (tool recall, response quality, latency)
- JSON output for CI result tracking and visualization

---

## Core Concepts

### EvaluationScenario

A scenario is a sequence of **steps** representing a complete conversation test case (e.g., a user workflow from query to action). Scenarios can define **shared mocks** that apply to every step.

```
EvaluationScenario
  name: str
  description: str
  steps: list[ConversationStep]
  shared_mocks: list[ToolMock]         # applies to all steps
```

### ConversationStep

One logical unit of a conversation. The runner drives the agent through up to `max_turns` to achieve the step goal.

```
ConversationStep
  user_message: str                    # initial message sent to the agent
  expected_tools: list[ExpectedToolCall]
  expected_answer: str                 # human-readable description of what a correct response looks like
  tool_mocks: list[ToolMock]           # step-specific mocks (override shared_mocks)
  max_turns: int = 5
  name: str | None = None              # optional label used in logs and metrics output
```

### ExpectedToolCall

Declares a tool that the agent is expected to call during a step.

```
ExpectedToolCall
  name: str
  required: bool = True          # if False, counted in recall only if called (optional tool)
  with_args: dict | None = None  # if set, tool call only matches if args are a superset of this dict
```

`with_args` performs a **shallow** subset match: every top-level key/value pair in `with_args` must be present in the actual tool call arguments. Extra keys are ignored. Nested dicts are compared by equality, not recursively subset-matched.

`tool_recall` is computed as: `len(required tools matched) / len(required tools)`.

Matching uses **set semantics**: a required tool is counted at most once regardless of how many times it was called. Calling a tool twice does not double-count it toward recall.

A tool call is considered "called" only if its name matches **and**, when `with_args` is specified, its arguments contain all expected key/value pairs.

### ToolMock

Replaces a tool's coroutine with a deterministic stub. Mocks are applied per-step and restored after.

```
ToolMock
  tool_name: str
  return_value: Any = None              # returned verbatim when the tool is invoked
  side_effect: Callable | Exception | None = None
                                        # if set, takes precedence over return_value:
                                        #   Exception instance → raised on every call
                                        #   Callable → called with the tool's args, return value used
```

`side_effect` enables testing error-handling paths and stateful sequences (e.g., a callable that returns different values on successive calls).

---

## Components

### ConversationRunner

Drives a scenario against the compiled graph. Each runner instance is bound to one `thread_id` (graph state isolation).

**Constructor:**
```python
ConversationRunner(
    graph: CompiledStateGraph,
    evaluator: Evaluator,
    all_tools: list[BaseTool],              # full tool registry for mock lookup
    context: Context,                       # agent configuration context
    scenario_timeout_seconds: float | None = None,  # optional wall-clock cap; raises asyncio.TimeoutError
)
```

**Public API:**
```python
async def run_scenario(scenario: EvaluationScenario) -> ConversationMetrics
```

Runs all steps sequentially. Stops early if a step fails. Saves JSON results to `tests/evaluation/output/{YYYYMMDD_HHMMSS}_{scenario_name}.json` (relative to the project root).

**Internals:**

`_run_step(index, step, shared_mocks) -> StepMetrics`
- Merges `shared_mocks` + `step.tool_mocks` (step overrides by tool name)
- Applies mocks via context manager
- Loops up to `max_turns`:
  1. Sends message, collects tool calls and latency
  2. Auto-approves all graph interrupts (tool confirmations) via `Command(resume="y")`
  3. Evaluator checks if step goal is complete
  4. If complete → break; if not → evaluator provides a follow-up message
- After loop, evaluates response quality and computes tool recall

`_send_and_collect(message: str) -> TurnResult`
- Invokes `graph.ainvoke({"messages": [HumanMessage(message)]})`
- Resolves all interrupts (auto-approve loop)
- Extracts `ToolCallRecord(name, args)` for each entry in `AIMessage.tool_calls`
- Returns `TurnResult(tools_called: list[ToolCallRecord], interrupt_count, latency_seconds)`

`_apply_mocks(mocks: list[ToolMock])` (context manager)
- Looks up each `ToolMock.tool_name` in the `all_tools` registry
- If `side_effect` is set: replaces `tool.coroutine` with a function that raises the exception or calls the callable
- Otherwise: replaces `tool.coroutine` with `async def _mock(*args, _val=mock_value, **kwargs): return _val`
- Restores originals on exit (even on exception)

---

### Evaluator

Uses an LLM (default: `openai/gpt-4o`) with structured output to judge step outcomes.

**Constructor:**
```python
Evaluator(model_name: str = "openai/gpt-4o")
```

**Methods:**

`check_step_completion(step, conversation_history, is_final_turn: bool = False) -> StepStatus`

Determines whether the step goal has been achieved based on the current step's conversation history.

```
StepStatus
  complete: bool
  next_user_message: str | None   # follow-up if not complete and not is_final_turn
  reasoning: str
```

The system prompt instructs the LLM to act as a non-technical user evaluating the agent's response against `step.expected_answer`. If incomplete and `is_final_turn=False`, it should generate a realistic follow-up message. When `is_final_turn=True` the evaluator skips generating `next_user_message` (it would be discarded anyway), saving one LLM call.

`evaluate_step(step, conversation_history, tools_called) -> StepEvaluation`

Judges the overall quality of the agent's response for a completed (or failed) step.

```
StepEvaluation
  response_quality: float   # 0.0–1.0
  reasoning: str
```

Criteria: correctness, appropriate tool usage, clarity, and goal achievement.

---

### Metrics

**ToolCallRecord** — a single tool invocation as observed during a step:

```
ToolCallRecord
  name: str
  args: dict    # the actual arguments passed to the tool
```

**StepMetrics** — per-step results:

| Field | Type | Description |
|---|---|---|
| `step_index` | int | Position in scenario |
| `step_name` | str \| None | `ConversationStep.name` if set |
| `initial_message` | str | First user message of the step |
| `num_turns` | int | Total turns taken |
| `tools_called` | list[ToolCallRecord] | All tool invocations across all turns (name + args) |
| `expected_tools` | list[ExpectedToolCall] | Expected tool declarations (name, required, with_args) |
| `tool_recall` | float | 0.0–1.0 |
| `response_quality` | float | 0.0–1.0 (LLM-judged; 0.0 if step failed without evaluation) |
| `step_completed` | bool | Whether evaluator confirmed completion |
| `latency_seconds` | float | Wall-clock time (includes interrupt loops) |
| `num_interrupts` | int | Number of tool confirmations auto-approved |

**ConversationMetrics** — scenario-level aggregates:

| Field | Type | Description |
|---|---|---|
| `scenario_name` | str | |
| `steps` | list[StepMetrics] | |
| `total_turns` | int | Sum across steps |
| `total_latency_seconds` | float | |
| `avg_latency_seconds` | float | `total_latency_seconds / total_turns` (per-turn average) |
| `avg_tool_recall` | float | Mean of step recall values |
| `avg_response_quality` | float | Mean of step quality values |
| `all_steps_completed` | bool | True only if every step completed |

---

## Pytest Integration

### Fixtures (session-scoped by default)

| Fixture | Scope | Returns | Notes |
|---|---|---|---|
| `eval_context` | session | `Context` | Agent config with test credentials |
| `eval_graph` | session | `CompiledStateGraph` | Compiled graph with `MemorySaver` |
| `all_tools` | session | `list[BaseTool]` | All tools for mock lookup |
| `evaluator` | session | `Evaluator` | LLM judge instance |
| `_clear_tool_cache` | function | — | autouse; clears tool cache between tests |
| `_require_api_key` | function | — | autouse; skips test if any required API key env var is unset (configured via `REQUIRED_API_KEYS` list in `conftest.py`) |

### Test Structure

```python
@pytest.mark.asyncio
@pytest.mark.evaluation
async def test_my_scenario(eval_context, eval_graph, evaluator, all_tools):
    scenario = build_my_scenario()
    runner = ConversationRunner(eval_graph, evaluator, all_tools, eval_context)
    metrics = await runner.run_scenario(scenario)

    assert metrics.all_steps_completed
    assert metrics.avg_tool_recall >= 0.5
    assert metrics.avg_response_quality >= 0.6
```

---

## Output Format

Results are saved to `tests/evaluation/output/{YYYYMMDD_HHMMSS}_{scenario_name}.json` (project root–relative). Both the runner and `view_eval.py` derive this path from the same `OUTPUT_DIR` constant.

```json
{
  "scenario": {
    "steps": [
      {
        "user_message": "...",
        "expected_tools": [{"name": "...", "required": true, "with_args": null}],
        "expected_answer": "..."
      }
    ]
  },
  "conversation": {
    "messages": [
      {"type": "human", "content": "..."},
      {"type": "ai", "content": "...", "tool_calls": [...]},
      {"type": "tool", "name": "...", "content": "..."}
    ]
  },
  "metrics": {
    "scenario_name": "...",
    "all_steps_completed": true,
    "avg_tool_recall": 0.85,
    "avg_response_quality": 0.72,
    "total_turns": 12,
    "steps": [...]
  }
}
```

---

## Evaluation Viewer (`view_eval.py`)

A standalone CLI tool that renders evaluation JSON output as a color-coded terminal report using `rich`.

### Usage

```
python view_eval.py [path]
```

- **With a path**: loads and renders that specific JSON file.
- **Without a path**: scans the `OUTPUT_DIR` (shared constant, overridable via `EVAL_OUTPUT_DIR` env var) for all timestamped files (`YYYYMMDD_HHMMSS_*.json`), groups them by scenario name, and auto-selects the **latest run** for each scenario. Files in the old format (raw message list instead of a dict) are skipped with an error.

### Rendered Output

The viewer prints three sections per evaluation result:

#### 1. Summary Panel

A bordered panel titled **Evaluation Summary** containing:

| Line | Content |
|---|---|
| Scenario & status | Scenario name + `PASS` (green) or `FAIL` (red) badge |
| Step count & latency | `Steps: N/M   Latency: Xm Ys   Avg/turn: Xm Ys` |
| Avg Tool Recall | Colored progress bar + percentage |
| Avg Response Quality | Colored progress bar + percentage |

#### 2. Steps Overview Table

A table with one row per scenario step:

| Column | Width | Notes |
|---|---|---|
| Step | 4 | Zero-indexed step number |
| User Message | 60 max | Truncated to 57 chars + `...` if longer |
| Status | 6 | ✓ (green) if completed, ✗ (red) if not |
| Tool Recall | 12 | Colored percentage |
| Quality | 12 | Colored percentage |
| Latency | 8 | Formatted as `Xm Ys` |
| Turns | 5 | Total turns taken |

#### 3. Step Detail (one panel per step)

Each step renders:

**Tool Comparison table** — three columns: `Tool`, `Expected`, `Called`:
- Required expected tools: labeled `required` (bold); mark is ✓ (green) if matched, `✗ MISS` (red) if not matched.
- Optional expected tools: labeled `optional` (dim); mark is ✓ if matched, `-` (dim) if not.
- Extra tools the agent called but were not expected: shown in dim with label `extra`.
- A call "matches" if the tool name matches and, when `with_args` is set, the actual args satisfy the subset check. Calls that matched by name but failed args are shown as `✗ ARG MISMATCH` (red) to distinguish from tools never called.

**Conversation replay** — each message printed in order:
- `human` messages: blue, prefixed `User: `
- `ai` messages with tool calls: cyan, prefixed `Agent [tool_call]: name(args)` — args JSON truncated to 100 chars
- `ai` messages with text: green, prefixed `Agent: ` — content truncated to 300 chars
- `tool` result messages: dim, prefixed `[tool_name]: ` — content truncated to 300 chars

### Color Coding

Scores (tool recall, response quality) use consistent thresholds everywhere:

| Range | Color |
|---|---|
| ≥ 80% | Green |
| 50–79% | Yellow |
| < 50% | Red |

Progress bars are 20 characters wide using Unicode block characters (`█` filled, `░` empty).

### File Discovery Details

- Only files whose names begin with a digit are considered (enforces the `YYYYMMDD_HHMMSS_` prefix).
- Files are sorted lexicographically; the last file per scenario name wins (timestamp sort order matches lexicographic order).
- Scenario name is extracted by stripping the timestamp prefix and `.json` suffix, then title-casing with spaces.

---

## LangGraph Assumptions

The framework assumes:

1. **Interrupt-based tool confirmation**: The graph has a node that calls `interrupt()` before executing certain tools. The runner auto-approves all interrupts by sending `Command(resume="y")`. Tools that skip confirmation (read-only) do not produce interrupts.

2. **State has a `messages` field**: The graph state is a dict with a `messages` key holding a list of LangChain `BaseMessage` objects.

3. **Tool calls on `AIMessage`**: The runner extracts called tool names from `AIMessage.tool_calls` — a list of dicts with at least a `"name"` key.

4. **Thread-based state isolation**: Graph state is scoped to a `thread_id` via `RunnableConfig`. Each `ConversationRunner` instance gets a fresh `uuid4()` thread ID.

5. **Tool coroutine is replaceable**: Tool mocking works by replacing `tool.coroutine` on `BaseTool` instances. This assumes tools are async and use LangChain's `BaseTool` interface. Because the `all_tools` list is session-scoped, `_apply_mocks` **must** restore originals unconditionally (even on exception) to avoid corrupting subsequent tests in the same session.

6. **`MemorySaver` for evaluation**: The compiled graph uses an in-memory checkpointer, so state persists across turns within a test but is discarded between test sessions.

---

## Invariants and Behavior

- **Additive mock resolution**: Step-level mocks override shared mocks by tool name. Tools not covered by any mock are executed normally (will fail if they make live API calls).
- **Early exit on step failure**: If any step fails (`step_completed=False`), the runner skips all remaining steps and returns partial metrics.
- **Max turns is a hard cap**: If the evaluator never confirms completion within `max_turns`, the step is marked failed.
- **`response_quality` is always evaluated**: Even for failed steps, `evaluate_step` is called after the turn loop so the score reflects partial effort. There is no automatic `0.0` shortcut — the LLM judge decides how to score an incomplete response.
- **Recall counts only required tools**: Optional tools (`required=False`) affect recall only if they were called (i.e., calling them is a bonus, not calling them is not a penalty).
- **Arg matching is a subset check**: When `with_args` is provided, a tool call matches only if every key/value in `with_args` is present in the actual call arguments. A call with the right name but wrong/missing args does not count toward recall.
- **Latency includes interrupt time**: `latency_seconds` in `TurnResult` measures wall clock from first `ainvoke` through all interrupt resolutions.
- **Evaluator sees current-step messages only**: `check_step_completion` and `evaluate_step` receive only the messages from the current step (since its `user_message`), not the full cross-step history. This keeps the completion judgment scoped to the goal at hand and avoids the evaluator being confused by earlier unrelated exchanges.

---

## Configuration Reference

| Parameter | Where | Default | Notes |
|---|---|---|---|
| `EVALUATOR_MODEL` | `evaluator.py` constant | `"openai/gpt-4o"` | Model used for LLM judging |
| `max_turns` | `ConversationStep` field | `5` | Per-step turn limit |
| `OUTPUT_DIR` | shared constant (imported by runner and viewer) | `tests/evaluation/output/` | Where JSON results are saved; overridable via `EVAL_OUTPUT_DIR` env var |
| `recursion_limit` | `eval_graph` fixture | `50` | LangGraph recursion limit |
| `scenario_timeout_seconds` | `ConversationRunner` constructor | `None` | Optional wall-clock timeout for the entire scenario; raises `asyncio.TimeoutError` if exceeded |
| `REQUIRED_API_KEYS` | `conftest.py` constant | `["OPENAI_API_KEY"]` | List of env vars that must be set; tests are skipped if any are missing |

---

## Adding a New Scenario

1. Create `scenarios/my_scenario.py` with a builder function:

```python
from tests.evaluation.scenarios.base import (
    EvaluationScenario, ConversationStep, ExpectedToolCall, ToolMock
)

def build_my_scenario() -> EvaluationScenario:
    return EvaluationScenario(
        name="my_scenario",
        description="Tests item lookup and creation workflow",
        shared_mocks=[
            # list_items is used in both steps, so it lives in shared_mocks
            ToolMock("list_items", [{"id": "item-1", "name": "Widget", "active": True}]),
        ],
        steps=[
            ConversationStep(
                name="list_active_items",
                user_message="Show me all active items",
                expected_tools=[ExpectedToolCall("list_items", with_args={"active": True})],
                expected_answer="Agent lists available items with their names and IDs",
                tool_mocks=[],
                max_turns=3,
            ),
            ConversationStep(
                name="create_item",
                user_message="Create a new item called Gadget",
                expected_tools=[
                    ExpectedToolCall("create_item", with_args={"name": "Gadget"}),
                    # Agent is expected to re-list items after creation to confirm
                    ExpectedToolCall("list_items", required=False),
                ],
                expected_answer="Agent confirms the item was created and shows the updated list",
                tool_mocks=[
                    # Override the shared list_items mock to include the newly created item
                    ToolMock("list_items", [
                        {"id": "item-1", "name": "Widget", "active": True},
                        {"id": "item-2", "name": "Gadget", "active": True},
                    ]),
                    ToolMock("create_item", {"id": "item-2", "name": "Gadget", "active": True}),
                ],
                max_turns=3,
            ),
        ],
    )
```

2. Create `test_my_scenario.py`:

```python
import pytest
from tests.evaluation.runner import ConversationRunner
from tests.evaluation.scenarios.my_scenario import build_my_scenario

@pytest.mark.asyncio
@pytest.mark.evaluation
async def test_my_scenario(eval_context, eval_graph, evaluator, all_tools):
    runner = ConversationRunner(eval_graph, evaluator, all_tools, eval_context)
    metrics = await runner.run_scenario(build_my_scenario())

    assert metrics.all_steps_completed
    assert metrics.avg_tool_recall >= 0.8
    assert metrics.avg_response_quality >= 0.6
```

---

## What This Framework Is Not

- **Not a load/performance testing tool**: One conversation at a time, no concurrency.
- **Not a unit test framework**: Does not mock the LLM; the agent's reasoning is exercised for real.
- **Not a regression snapshot tool**: Evaluations are LLM-judged and probabilistic, not deterministic diffs.
- **Not stateless between turns**: Graph state accumulates within a scenario, which is intentional — it mirrors real user sessions.
