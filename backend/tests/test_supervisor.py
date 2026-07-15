import pytest
from langchain_core.messages import AIMessage

from agents import supervisor


class FakeBoundLlm:
    def __init__(self, tool_calls: list[dict]) -> None:
        self.tool_calls = tool_calls

    async def ainvoke(self, messages: list[object]) -> AIMessage:
        return AIMessage(content="", tool_calls=self.tool_calls)


class FakeLlm:
    def __init__(self, tool_calls: list[dict]) -> None:
        self.tool_calls = tool_calls
        self.bound_tools: list[object] = []

    def bind_tools(self, tools: list[object]) -> FakeBoundLlm:
        self.bound_tools = tools
        return FakeBoundLlm(self.tool_calls)


def make_state() -> dict:
    return {
        "user_input": "Explain Python decorators and show an example",
        "agents_to_run": [],
        "research_output": None,
        "coding_output": None,
        "summarizer_output": None,
        "critic_output": None,
        "final_answer": None,
        "errors": [],
    }


@pytest.mark.asyncio
async def test_supervisor_routes_native_tool_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    llm = FakeLlm(
        [
            {"name": "delegate_to_research", "id": "call-1", "args": {}},
            {"name": "delegate_to_coding", "id": "call-2", "args": {}},
        ]
    )
    monkeypatch.setattr(supervisor, "get_llm", lambda: llm)

    result = await supervisor.supervisor_node(make_state())

    assert result["agents_to_run"] == ["research", "coding"]
    assert result["delegations"] == ["research", "coding"]
    assert len(llm.bound_tools) == 4


@pytest.mark.asyncio
async def test_supervisor_ignores_unknown_and_duplicate_tool_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = FakeLlm(
        [
            {"name": "delegate_to_research", "id": "call-1", "args": {}},
            {"name": "not_a_delegate", "id": "call-2", "args": {}},
            {"name": "delegate_to_research", "id": "call-3", "args": {}},
        ]
    )
    monkeypatch.setattr(supervisor, "get_llm", lambda: llm)

    result = await supervisor.supervisor_node(make_state())

    assert result["agents_to_run"] == ["research"]
    assert result["delegations"] == ["research"]
