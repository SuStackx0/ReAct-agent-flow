from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage

from graph.graph import should_continue, MAX_ITERATIONS
from schemas.events import AgentEvent


def make_state(tool_calls: list | None, iterations: int = 1) -> dict:
    msg = AIMessage(content="", tool_calls=tool_calls or [])
    return {"messages": [HumanMessage(content="q"), msg], "iterations": iterations}


def test_should_continue_routes_to_tools_when_tool_calls_present() -> None:
    state = make_state([{"name": "research", "id": "c1", "args": {}}], iterations=1)
    assert should_continue(state) == "tools"


def test_should_continue_ends_when_no_tool_calls() -> None:
    state = make_state([], iterations=1)
    assert should_continue(state) == "__end__"


def test_should_continue_ends_at_max_iterations() -> None:
    state = make_state([{"name": "research", "id": "c1", "args": {}}],
                       iterations=MAX_ITERATIONS)
    assert should_continue(state) == "__end__"


def test_tool_call_is_a_valid_event_type() -> None:
    event = AgentEvent(event="tool_call", agent="supervisor", message="research")
    assert event.event == "tool_call"


def test_frontend_handles_tool_call_events() -> None:
    source = Path("frontend/app.py").read_text()
    assert 'etype == "tool_call"' in source
