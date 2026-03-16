"""A simple example LangGraph agent with two tools: search_notes and create_note.

This agent is intentionally generic — it demonstrates the evaluation framework
without coupling to any real external service. The tools have no real
implementation; they are always mocked during evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool, tool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph

# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


@tool
async def search_notes(query: str, limit: int = 5) -> list[dict[str, Any]]:
    """Search existing notes by keyword. Returns a list of matching notes."""
    # Real implementation would query a database.
    # During evaluation this coroutine is always replaced by a ToolMock.
    return []


@tool
async def create_note(title: str, content: str) -> dict[str, Any]:
    """Create a new note with the given title and content."""
    return {"id": "placeholder", "title": title, "content": content}


TOOLS: list[BaseTool] = [search_notes, create_note]  # type: ignore[list-item]


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


@dataclass
class AgentConfig:
    """Configuration for the example agent."""

    additional_instructions: str = ""


def build_agent(
    config: AgentConfig,
    llm: BaseChatModel,
    checkpointer: BaseCheckpointSaver,  # type: ignore[type-arg]
) -> CompiledStateGraph:
    """Build the example notes agent using create_react_agent.

    Args:
        config: Agent configuration (system prompt additions, etc.).
        llm: Any LangChain-compatible chat model, already instantiated.
        checkpointer: LangGraph checkpointer (use ``MemorySaver`` for tests).
    """
    system_prompt = (
        "You are a helpful notes assistant. "
        "Use the available tools to search and manage notes. "
        + config.additional_instructions
    )
    return create_agent(  # type: ignore[return-value]
        llm, TOOLS, system_prompt=system_prompt, checkpointer=checkpointer
    )
