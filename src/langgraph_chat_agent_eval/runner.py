from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.types import Command

from .evaluator import Evaluator
from .models import (
    ConversationMetrics,
    ConversationStep,
    EvaluationScenario,
    ExpectedToolCall,
    StepMetrics,
    ToolCallRecord,
    ToolMock,
    TurnResult,
)


def _find_project_root() -> Path:
    """Walk up from this file until a directory containing pyproject.toml is found."""
    candidate = Path(__file__).resolve().parent
    while candidate != candidate.parent:
        if (candidate / "pyproject.toml").exists():
            return candidate
        candidate = candidate.parent
    return Path.cwd()


OUTPUT_DIR = Path(
    os.environ.get("EVAL_OUTPUT_DIR")
    or str(_find_project_root() / "tests" / "evaluation" / "output")
)


class ConversationRunner:
    """Drives an :class:`EvaluationScenario` against a compiled LangGraph.

    Each instance is bound to a unique ``thread_id`` so graph state is
    isolated from other runners in the same pytest session.

    Args:
        graph: A compiled ``StateGraph`` with a ``MemorySaver`` checkpointer.
        evaluator: LLM judge used for step-completion and quality checks.
        all_tools: Full tool registry — used for mock lookup by name.
        context: Agent configuration context (passed through for fixture use;
            not directly used by the runner itself).
        scenario_timeout_seconds: Optional wall-clock cap for the entire
            scenario. Raises ``asyncio.TimeoutError`` if exceeded.
    """

    def __init__(
        self,
        graph: Any,  # CompiledStateGraph — no type stubs available for langgraph
        evaluator: Evaluator,
        all_tools: list[BaseTool],
        context: Any,
        scenario_timeout_seconds: float | None = None,
    ) -> None:
        self._graph = graph
        self._evaluator = evaluator
        self._all_tools = all_tools
        self._context = context
        self._scenario_timeout_seconds = scenario_timeout_seconds
        self._thread_id = str(uuid4())
        # Full cross-step message log — populated during _send_and_collect,
        # used only for the JSON output file.
        self._all_messages: list[BaseMessage] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def run_scenario(self, scenario: EvaluationScenario) -> ConversationMetrics:
        """Run all steps sequentially and save JSON results on completion."""
        coro = self._run_scenario_inner(scenario)
        if self._scenario_timeout_seconds is not None:
            metrics = await asyncio.wait_for(
                coro, timeout=self._scenario_timeout_seconds
            )
        else:
            metrics = await coro
        self._save_results(scenario, metrics)
        return metrics

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    async def _run_scenario_inner(
        self, scenario: EvaluationScenario
    ) -> ConversationMetrics:
        step_metrics: list[StepMetrics] = []
        for index, step in enumerate(scenario.steps):
            sm = await self._run_step(index, step, scenario.shared_mocks)
            step_metrics.append(sm)
            if not sm.step_completed:
                break  # early exit; remaining steps are skipped

        total_turns = sum(s.num_turns for s in step_metrics)
        total_latency = sum(s.latency_seconds for s in step_metrics)
        n = len(step_metrics)
        return ConversationMetrics(
            scenario_name=scenario.name,
            steps=step_metrics,
            total_turns=total_turns,
            total_latency_seconds=total_latency,
            avg_latency_seconds=total_latency / total_turns if total_turns > 0 else 0.0,
            avg_tool_recall=sum(s.tool_recall for s in step_metrics) / n if n else 0.0,
            avg_response_quality=(
                sum(s.response_quality for s in step_metrics) / n if n else 0.0
            ),
            all_steps_completed=all(s.step_completed for s in step_metrics),
        )

    async def _run_step(
        self,
        index: int,
        step: ConversationStep,
        shared_mocks: list[ToolMock],
    ) -> StepMetrics:
        # Merge mocks: shared first, then step-level overrides by tool name.
        mock_map: dict[str, ToolMock] = {m.tool_name: m for m in shared_mocks}
        mock_map.update({m.tool_name: m for m in step.tool_mocks})
        merged_mocks = list(mock_map.values())

        step_start = time.monotonic()
        # Record where this step begins in the global message log so we can
        # slice out current-step messages for the evaluator.
        step_msg_start = len(self._all_messages)
        all_tools_called: list[ToolCallRecord] = []
        total_interrupts = 0
        num_turns = 0
        step_completed = False
        current_message = step.user_message
        step_history: list[BaseMessage] = []

        async with self._apply_mocks(merged_mocks):
            for turn in range(step.max_turns):
                is_final_turn = turn == step.max_turns - 1
                turn_result = await self._send_and_collect(current_message)

                # Current-step messages only — passed to the evaluator.
                step_history = self._all_messages[step_msg_start:]

                all_tools_called.extend(turn_result.tools_called)
                total_interrupts += turn_result.interrupt_count
                num_turns += 1

                status = self._evaluator.check_step_completion(
                    step, step_history, is_final_turn=is_final_turn
                )
                if status.complete:
                    step_completed = True
                    break
                if is_final_turn or status.next_user_message is None:
                    break
                current_message = status.next_user_message

        evaluation = self._evaluator.evaluate_step(step, step_history, all_tools_called)
        tool_recall = self._compute_tool_recall(step.expected_tools, all_tools_called)

        return StepMetrics(
            step_index=index,
            step_name=step.name,
            initial_message=step.user_message,
            num_turns=num_turns,
            tools_called=all_tools_called,
            expected_tools=step.expected_tools,
            tool_recall=tool_recall,
            response_quality=evaluation.response_quality,
            step_completed=step_completed,
            latency_seconds=time.monotonic() - step_start,
            num_interrupts=total_interrupts,
        )

    async def _send_and_collect(self, message: str) -> TurnResult:
        """Send one message to the graph, resolve all interrupts, and return results."""
        config = RunnableConfig(configurable={"thread_id": self._thread_id})
        count_before = len(self._all_messages)
        start = time.monotonic()

        result: dict[str, Any] = await self._graph.ainvoke(  # type: ignore[assignment]
            {"messages": [HumanMessage(content=message)]},
            config=config,
        )

        # Resolve graph interrupts (tool confirmation prompts).
        interrupt_count = 0
        while self._graph.get_state(config).next:
            interrupt_count += 1
            result = await self._graph.ainvoke(Command(resume="y"), config=config)  # type: ignore[assignment]

        # Extract new messages produced by this invocation cycle.
        all_result_msgs: list[BaseMessage] = result.get("messages", [])  # type: ignore[assignment]
        new_messages = all_result_msgs[count_before:]
        self._all_messages.extend(new_messages)

        # Collect tool call records from AI messages.
        tools_called: list[ToolCallRecord] = []
        for msg in new_messages:
            if isinstance(msg, AIMessage) and msg.tool_calls:
                for tc in msg.tool_calls:
                    tools_called.append(
                        ToolCallRecord(
                            name=tc["name"],
                            args=dict(tc.get("args") or {}),
                        )
                    )

        return TurnResult(
            tools_called=tools_called,
            interrupt_count=interrupt_count,
            latency_seconds=time.monotonic() - start,
        )

    @asynccontextmanager
    async def _apply_mocks(self, mocks: list[ToolMock]) -> AsyncIterator[None]:
        """Context manager that patches tool coroutines and restores them on exit."""
        tool_lookup: dict[str, BaseTool] = {t.name: t for t in self._all_tools}
        originals: dict[str, Any] = {}

        for mock in mocks:
            tool = tool_lookup.get(mock.tool_name)
            if tool is None:
                continue

            originals[mock.tool_name] = getattr(tool, "coroutine", None)

            if mock.side_effect is not None:
                if isinstance(mock.side_effect, Exception):
                    exc = mock.side_effect

                    async def _raise(
                        *args: Any, _exc: Exception = exc, **kwargs: Any
                    ) -> Any:
                        raise _exc

                    setattr(tool, "coroutine", _raise)
                else:
                    fn = mock.side_effect

                    async def _call(
                        *args: Any, _fn: Any = fn, **kwargs: Any
                    ) -> Any:
                        res = _fn(*args, **kwargs)
                        if asyncio.iscoroutine(res):
                            return await res
                        return res

                    setattr(tool, "coroutine", _call)
            else:
                val = mock.return_value

                async def _return(*args: Any, _val: Any = val, **kwargs: Any) -> Any:
                    return _val

                setattr(tool, "coroutine", _return)

        try:
            yield
        finally:
            # Always restore originals — even on exception — because all_tools
            # is session-scoped and shared across tests.
            for tool_name, original in originals.items():
                t = tool_lookup.get(tool_name)
                if t is not None:
                    setattr(t, "coroutine", original)

    def _compute_tool_recall(
        self,
        expected_tools: list[ExpectedToolCall],
        tools_called: list[ToolCallRecord],
    ) -> float:
        """Compute recall as matched-required / total-required (set semantics)."""
        required = [e for e in expected_tools if e.required]
        if not required:
            return 1.0

        matched: set[str] = set()
        for expected in required:
            for actual in tools_called:
                if actual.name != expected.name:
                    continue
                if expected.with_args is None:
                    matched.add(expected.name)
                    break
                # Shallow subset check.
                if all(actual.args.get(k) == v for k, v in expected.with_args.items()):
                    matched.add(expected.name)
                    break

        return len(matched) / len(required)

    def _save_results(
        self, scenario: EvaluationScenario, metrics: ConversationMetrics
    ) -> None:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = OUTPUT_DIR / f"{timestamp}_{scenario.name}.json"

        def _serialize_msg(msg: BaseMessage) -> dict[str, Any]:
            base: dict[str, Any] = {
                "type": msg.type,
                "content": msg.content if isinstance(msg.content, str) else str(msg.content),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
            }
            if isinstance(msg, AIMessage) and msg.tool_calls:
                base["tool_calls"] = [
                    {"name": tc["name"], "args": tc.get("args", {})}
                    for tc in msg.tool_calls
                ]
            name = getattr(msg, "name", None)
            if name:
                base["name"] = name
            return base

        payload: dict[str, Any] = {
            "scenario": {
                "steps": [
                    {
                        "user_message": s.user_message,
                        "expected_tools": [e.model_dump() for e in s.expected_tools],
                        "expected_answer": s.expected_answer,
                    }
                    for s in scenario.steps
                ]
            },
            "conversation": {
                "messages": [_serialize_msg(m) for m in self._all_messages]
            },
            "metrics": metrics.model_dump(),
        }
        filename.write_text(json.dumps(payload, indent=2, default=str))
