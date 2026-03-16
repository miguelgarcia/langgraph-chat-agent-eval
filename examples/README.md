# Example: notes agent

A minimal end-to-end example showing how to use `langgraph-chat-agent-eval` to evaluate a LangGraph agent.

## What's in here

```
examples/
├── conftest.py                  # pytest fixtures: wires the agent, tools, and evaluator
├── my_agent/
│   └── agent.py                 # a simple notes agent built with create_agent
├── scenarios/
│   └── notes_scenario.py        # a 2-step EvaluationScenario
└── test_notes_scenario.py       # the pytest test
```

### The agent (`my_agent/agent.py`)

A generic notes assistant with two tools:

- `search_notes(query, limit)` — search notes by keyword
- `create_note(title, content)` — create a new note

Built with `langchain.agents.create_agent`. The tools have no real implementation — they are always replaced by `ToolMock`s during evaluation, so no database or external service is needed.

### The scenario (`scenarios/notes_scenario.py`)

Two steps that represent a realistic user workflow:

| Step | User message | Expected tools |
|---|---|---|
| `search_existing_notes` | "Find my notes about meetings" | `search_notes(query="meetings")` required |
| `create_new_note` | "Create a note titled 'Follow-up Tasks'…" | `create_note(title="Follow-up Tasks")` required, `search_notes` optional |

The shared mock for `search_notes` returns two pre-canned notes. The `create_note` mock in step 2 returns the newly created note. The step-level mock for `search_notes` in step 2 overrides the shared one to include the new note, simulating the state change.

### The fixtures (`conftest.py`)

Overrides the four abstract fixtures from the framework:

| Fixture | Value |
|---|---|
| `eval_context` | `AgentConfig()` |
| `eval_graph` | `create_agent(ChatOpenAI("gpt-4o-mini"), ...)` with `MemorySaver` |
| `all_tools` | `[search_notes, create_note]` |
| `evaluator` | `Evaluator(llm=ChatOpenAI("gpt-4o"))` |

The agent uses `gpt-4o-mini` to keep costs low. The evaluator uses `gpt-4o` for better judgment quality. Swap either for any LangChain-compatible provider.

## Running

From the repo root:

```bash
export OPENAI_API_KEY=sk-...
uv run pytest examples/ -v
```

To target just this example explicitly:

```bash
uv run pytest examples/test_notes_scenario.py -v
```

## Viewing results

```bash
uv run eval-view
```

This will auto-select the latest result for each scenario and render a color-coded terminal report showing step completion, tool recall, response quality, and the full conversation replay.

## Adapting to your own agent

1. Replace `my_agent/agent.py` with your agent's `build_graph` and tool list.
2. Update `conftest.py` to wire your graph, tools, and preferred LLM into the fixtures.
3. Write your own scenario in `scenarios/` — model it after `notes_scenario.py`.
4. Copy `test_notes_scenario.py` and point it at your scenario builder.
