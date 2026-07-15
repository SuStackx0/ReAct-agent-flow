from pathlib import Path

from graph.graph import route_after_supervisor
from schemas.events import AgentEvent


def test_critic_is_not_a_parallel_route() -> None:
    state = {"agents_to_run": ["research", "critic", "coding"]}

    assert route_after_supervisor(state) == ["research", "coding"]


def test_tool_call_is_an_event_type() -> None:
    event = AgentEvent(
        event="tool_call",
        agent="supervisor",
        message="delegate_to_research",
    )

    assert event.event == "tool_call"


def test_frontend_handles_tool_call_events() -> None:
    source = Path("frontend/app.py").read_text()

    assert 'etype == "tool_call"' in source
