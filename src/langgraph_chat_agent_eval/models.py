from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel


class ToolCallRecord(BaseModel):
    """A single tool invocation observed during a step."""

    name: str
    args: dict[str, Any]


class ExpectedToolCall(BaseModel):
    """Declares a tool the agent is expected to call during a step."""

    name: str
    required: bool = True
    with_args: dict[str, Any] | None = None


class ToolMock(BaseModel):
    """Replaces a tool's coroutine with a deterministic stub.

    ``side_effect`` takes precedence over ``return_value`` when set:
    - An ``Exception`` instance is raised on every call.
    - A callable is invoked with the tool's arguments; its return value is used.
    """

    model_config = {"arbitrary_types_allowed": True}

    tool_name: str
    return_value: Any = None
    side_effect: Callable[..., Any] | Exception | None = None


class ConversationStep(BaseModel):
    """One logical unit of a conversation.

    The runner drives the agent through up to ``max_turns`` to achieve the
    goal described by ``expected_answer``.
    """

    user_message: str
    expected_tools: list[ExpectedToolCall] = []
    expected_answer: str
    tool_mocks: list[ToolMock] = []
    max_turns: int = 5
    name: str | None = None


class EvaluationScenario(BaseModel):
    """A sequence of steps representing a complete conversation test case."""

    name: str
    description: str
    steps: list[ConversationStep]
    shared_mocks: list[ToolMock] = []


# ---------------------------------------------------------------------------
# LLM structured-output models (must be Pydantic for .with_structured_output)
# ---------------------------------------------------------------------------


class StepStatus(BaseModel):
    """LLM judge output for step-completion checks."""

    complete: bool
    next_user_message: str | None = None
    reasoning: str


class StepEvaluation(BaseModel):
    """LLM judge output for response-quality evaluation."""

    response_quality: float  # 0.0–1.0
    reasoning: str


# ---------------------------------------------------------------------------
# Metrics models
# ---------------------------------------------------------------------------


class TurnResult(BaseModel):
    """Result from a single send-and-collect cycle."""

    tools_called: list[ToolCallRecord]
    interrupt_count: int
    latency_seconds: float


class StepMetrics(BaseModel):
    """Per-step evaluation results."""

    step_index: int
    step_name: str | None
    initial_message: str
    num_turns: int
    tools_called: list[ToolCallRecord]
    expected_tools: list[ExpectedToolCall]
    tool_recall: float
    response_quality: float
    step_completed: bool
    latency_seconds: float
    num_interrupts: int


class ConversationMetrics(BaseModel):
    """Scenario-level aggregated results."""

    scenario_name: str
    steps: list[StepMetrics]
    total_turns: int
    total_latency_seconds: float
    avg_latency_seconds: float  # total_latency_seconds / total_turns
    avg_tool_recall: float
    avg_response_quality: float
    all_steps_completed: bool
