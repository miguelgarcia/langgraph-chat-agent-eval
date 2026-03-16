"""Pytest configuration for the evaluation examples.

Wires up the four abstract fixtures from the framework using the example
notes agent. Swap out the LLM and agent here to evaluate your own agent.
"""

from __future__ import annotations

import pytest
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.state import CompiledStateGraph
from my_agent.agent import TOOLS, AgentConfig, build_agent

from langgraph_chat_agent_eval import Evaluator

# Pull in the framework fixtures (eval_context, eval_graph, all_tools,
# evaluator, _clear_tool_cache).
pytest_plugins = ["langgraph_chat_agent_eval.fixtures"]


@pytest.fixture(scope="session")
def eval_context() -> AgentConfig:
    return AgentConfig()


@pytest.fixture(scope="session")
def eval_graph(eval_context: AgentConfig) -> CompiledStateGraph:
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    return build_agent(eval_context, llm=llm, checkpointer=MemorySaver())


@pytest.fixture(scope="session")
def all_tools(eval_context: AgentConfig) -> list[BaseTool]:
    return list(TOOLS)


@pytest.fixture(scope="session")
def evaluator() -> Evaluator:
    # Use a capable model for judging — substitute another provider as needed.
    return Evaluator(llm=ChatOpenAI(model="gpt-4o", temperature=0))
