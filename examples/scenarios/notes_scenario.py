"""Two-step scenario: search for notes, then create a new one.

Demonstrates:
- Shared mocks (search_notes returns the same data across steps).
- Step-level mock override (search_notes returns updated data in step 2).
- ``with_args`` to verify the agent passes the right arguments.
- Optional tool (re-listing after creation is a nice-to-have, not required).
"""

from __future__ import annotations

from langgraph_chat_agent_eval import (
    ConversationStep,
    EvaluationScenario,
    ExpectedToolCall,
    ToolMock,
)


def build_notes_scenario() -> EvaluationScenario:
    return EvaluationScenario(
        name="search_and_create_notes",
        description="User searches for notes then creates a new one",
        shared_mocks=[
            # list returned by search_notes in step 1 (and as fallback in step 2)
            ToolMock(
                tool_name="search_notes",
                return_value=[
                    {
                        "id": "note-1",
                        "title": "Meeting Notes",
                        "content": "Q1 planning meeting summary",
                    },
                    {
                        "id": "note-2",
                        "title": "Ideas",
                        "content": "Product ideas for next quarter",
                    },
                ],
            ),
        ],
        steps=[
            ConversationStep(
                name="search_existing_notes",
                user_message="Find my notes about meetings",
                expected_tools=[
                    ExpectedToolCall(
                        name="search_notes",
                        required=True,
                        with_args={"query": "meetings"},
                    ),
                ],
                expected_answer=(
                    "Agent shows a list of relevant notes including the 'Meeting Notes' entry"
                ),
                tool_mocks=[],
                max_turns=3,
            ),
            ConversationStep(
                name="create_new_note",
                user_message=(
                    "Create a note titled 'Follow-up Tasks' with content 'Send recap email'"
                ),
                expected_tools=[
                    ExpectedToolCall(
                        name="create_note",
                        required=True,
                        with_args={"title": "Follow-up Tasks"},
                    ),
                    # Nice-to-have: agent re-lists notes to confirm creation
                    ExpectedToolCall(name="search_notes", required=False),
                ],
                expected_answer=(
                    "Agent confirms the note 'Follow-up Tasks' was created successfully"
                ),
                tool_mocks=[
                    ToolMock(
                        tool_name="create_note",
                        return_value={
                            "id": "note-3",
                            "title": "Follow-up Tasks",
                            "content": "Send recap email",
                        },
                    ),
                    # Override shared mock so search returns the updated list
                    ToolMock(
                        tool_name="search_notes",
                        return_value=[
                            {
                                "id": "note-1",
                                "title": "Meeting Notes",
                                "content": "Q1 planning meeting summary",
                            },
                            {
                                "id": "note-2",
                                "title": "Ideas",
                                "content": "Product ideas for next quarter",
                            },
                            {
                                "id": "note-3",
                                "title": "Follow-up Tasks",
                                "content": "Send recap email",
                            },
                        ],
                    ),
                ],
                max_turns=3,
            ),
        ],
    )
