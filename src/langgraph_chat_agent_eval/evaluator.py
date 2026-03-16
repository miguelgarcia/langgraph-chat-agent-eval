from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from .models import ConversationStep, StepEvaluation, StepStatus, ToolCallRecord

_COMPLETION_SYSTEM = """\
You are evaluating whether an AI assistant has successfully completed a task.

Task goal: {expected_answer}

Review the conversation below and decide:
- complete: true if the agent has fully addressed the user's request as described by the goal.
- reasoning: brief explanation of your judgment.
- next_user_message: if incomplete, a realistic follow-up message a non-technical user would send \
to nudge the agent toward completing the task. {final_turn_instruction}

Be concise. Judge only against the stated goal, not general response quality."""

_FINAL_TURN_INSTRUCTION = "Since this is the last allowed turn, set next_user_message to null."
_NON_FINAL_TURN_INSTRUCTION = ""

_EVALUATION_SYSTEM = """\
You are evaluating the quality of an AI assistant's response to a user task.

Task goal: {expected_answer}

Expected tools: {expected_tools}
Tools actually called: {tools_called}

Score the response 0.0–1.0 on these criteria:
- Correctness: did the agent produce accurate information / take the right action?
- Tool usage: did it call the appropriate tools with reasonable arguments?
- Clarity: was the response clear and understandable?
- Goal achievement: did it ultimately satisfy the user's need?

Provide a single combined response_quality score and a brief reasoning."""


def _format_history(messages: list[BaseMessage]) -> str:
    lines: list[str] = []
    for msg in messages:
        role = type(msg).__name__.replace("Message", "")
        content = msg.content if isinstance(msg.content, str) else str(msg.content)  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


class Evaluator:
    """LLM-as-judge for step completion and response quality.

    Accepts any LangChain-compatible ``BaseChatModel`` — provider-agnostic.

    Example::

        from langchain_openai import ChatOpenAI
        evaluator = Evaluator(llm=ChatOpenAI(model="gpt-4o", temperature=0))
    """

    def __init__(self, llm: BaseChatModel) -> None:
        self._completion_checker = llm.with_structured_output(StepStatus)
        self._quality_judge = llm.with_structured_output(StepEvaluation)

    def check_step_completion(
        self,
        step: ConversationStep,
        conversation_history: list[BaseMessage],
        is_final_turn: bool = False,
    ) -> StepStatus:
        """Determine if the current step goal has been achieved.

        Receives only the current step's messages, not the full cross-step
        history. When ``is_final_turn=True`` the evaluator is instructed not
        to generate a follow-up message (it would be discarded anyway).
        """
        final_instruction = (
            _FINAL_TURN_INSTRUCTION if is_final_turn else _NON_FINAL_TURN_INSTRUCTION
        )
        system = _COMPLETION_SYSTEM.format(
            expected_answer=step.expected_answer,
            final_turn_instruction=final_instruction,
        )
        transcript = _format_history(conversation_history)
        messages = [
            SystemMessage(content=system),
            HumanMessage(content=f"Conversation:\n{transcript}"),
        ]
        result = self._completion_checker.invoke(messages)
        assert isinstance(result, StepStatus)
        return result

    def evaluate_step(
        self,
        step: ConversationStep,
        conversation_history: list[BaseMessage],
        tools_called: list[ToolCallRecord],
    ) -> StepEvaluation:
        """Judge the overall quality of the agent's response for this step.

        Called after the turn loop completes (whether the step succeeded or not).
        """
        expected = [e.name for e in step.expected_tools if e.required]
        actual = [t.name for t in tools_called]
        system = _EVALUATION_SYSTEM.format(
            expected_answer=step.expected_answer,
            expected_tools=", ".join(expected) if expected else "(none)",
            tools_called=", ".join(actual) if actual else "(none)",
        )
        transcript = _format_history(conversation_history)
        messages = [
            SystemMessage(content=system),
            HumanMessage(content=f"Conversation:\n{transcript}"),
        ]
        result = self._quality_judge.invoke(messages)
        assert isinstance(result, StepEvaluation)
        return result
