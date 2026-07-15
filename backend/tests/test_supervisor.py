import pytest
from langchain_core.messages import AIMessage, HumanMessage

from agents import supervisor as sup_module
from agents.supervisor import supervisor_node


class FakeBound:
    def __init__(self, tool_calls: list[dict]) -> None:
        self.tool_calls = tool_calls

    async def ainvoke(self, messages: list) -> AIMessage:
        return AIMessage(content="", tool_calls=self.tool_calls)


class FakeLlm:
    def __init__(self, tool_calls: list[dict]) -> None:
        self._tool_calls = tool_calls

    def bind_tools(self, tools: list) -> FakeBound:
        return FakeBound(self._tool_calls)


def make_state(tool_calls: list[dict] | None = None) -> dict:
    return {
        "messages": [HumanMessage(content="Explain BST and show Python code")],
        "iterations": 0,
    }


@pytest.mark.asyncio
async def test_supervisor_returns_messages_and_increments_iterations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = FakeLlm([{"name": "research", "id": "c1", "args": {"query": "BST"}}])
    monkeypatch.setattr(sup_module, "get_llm", lambda: llm)

    result = await supervisor_node(make_state())

    assert result["iterations"] == 1
    assert len(result["messages"]) == 1
    assert isinstance(result["messages"][0], AIMessage)


@pytest.mark.asyncio
async def test_supervisor_with_no_tool_calls_signals_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = FakeLlm([])  # empty tool_calls → supervisor is satisfied
    monkeypatch.setattr(sup_module, "get_llm", lambda: llm)

    result = await supervisor_node(make_state())

    msg = result["messages"][0]
    assert not getattr(msg, "tool_calls", None)
