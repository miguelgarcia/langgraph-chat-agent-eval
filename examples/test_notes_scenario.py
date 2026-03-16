"""End-to-end evaluation test for the notes scenario."""

from __future__ import annotations

import pytest
from langchain_core.tools import BaseTool
from langgraph.graph.state import CompiledStateGraph
from scenarios.notes_scenario import build_notes_scenario

from langgraph_chat_agent_eval import ConversationRunner, Evaluator


@pytest.mark.asyncio
@pytest.mark.evaluation
async def test_search_and_create_notes(
    eval_context: object,
    eval_graph: CompiledStateGraph,
    evaluator: Evaluator,
    all_tools: list[BaseTool],
) -> None:
    scenario = build_notes_scenario()
    runner = ConversationRunner(eval_graph, evaluator, all_tools, eval_context)
    metrics = await runner.run_scenario(scenario)

    assert metrics.all_steps_completed, (
        "Not all steps completed: "
        + str([(s.step_name, s.step_completed) for s in metrics.steps])
    )
    assert metrics.avg_tool_recall >= 0.8, f"Tool recall too low: {metrics.avg_tool_recall}"
    assert metrics.avg_response_quality >= 0.6, (
        f"Response quality too low: {metrics.avg_response_quality}"
    )
