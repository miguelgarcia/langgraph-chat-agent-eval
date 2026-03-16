"""Pytest fixtures for the evaluation framework.

Import these in your ``conftest.py`` via::

    pytest_plugins = ["langgraph_chat_agent_eval.fixtures"]

Then override the abstract fixtures (``eval_context``, ``eval_graph``,
``all_tools``, ``evaluator``) in your own ``conftest.py``.
"""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.tools import BaseTool

from .evaluator import Evaluator


@pytest.fixture(scope="session")
def eval_context() -> Any:
    """Agent configuration context.

    Override in your ``conftest.py``::

        @pytest.fixture(scope="session")
        def eval_context() -> MyConfig:
            return MyConfig(...)
    """
    raise NotImplementedError(
        "eval_context fixture must be overridden in your conftest.py. "
        "Return your agent's configuration or context object."
    )


@pytest.fixture(scope="session")
def eval_graph(eval_context: Any) -> Any:
    """Compiled LangGraph ``StateGraph``.

    Override in your ``conftest.py``::

        @pytest.fixture(scope="session")
        def eval_graph(eval_context: MyConfig):
            return build_my_agent(eval_context, checkpointer=MemorySaver())
    """
    raise NotImplementedError(
        "eval_graph fixture must be overridden in your conftest.py. "
        "Return a compiled StateGraph with a MemorySaver checkpointer."
    )


@pytest.fixture(scope="session")
def all_tools(eval_context: Any) -> list[BaseTool]:
    """All tools for mock lookup.

    Override in your ``conftest.py``::

        @pytest.fixture(scope="session")
        def all_tools(eval_context: MyConfig) -> list[BaseTool]:
            return get_my_tools(eval_context)
    """
    raise NotImplementedError(
        "all_tools fixture must be overridden in your conftest.py. "
        "Return the list of BaseTool instances your agent uses."
    )


@pytest.fixture(scope="session")
def evaluator() -> Evaluator:
    """LLM judge instance.

    Override in your ``conftest.py`` to use your preferred model provider::

        @pytest.fixture(scope="session")
        def evaluator() -> Evaluator:
            from langchain_openai import ChatOpenAI
            return Evaluator(llm=ChatOpenAI(model="gpt-4o", temperature=0))
    """
    raise NotImplementedError(
        "evaluator fixture must be overridden in your conftest.py. "
        "Construct Evaluator(llm=YourChatModel(...)) with any LangChain-compatible provider."
    )


@pytest.fixture(autouse=True)
def _clear_tool_cache(all_tools: list[BaseTool]) -> None:  # pyright: ignore[reportUnusedFunction]
    """Clear per-tool caching between tests.

    No-op by default. Override in your ``conftest.py`` if your tools cache
    state that should be reset between test runs.
    """
