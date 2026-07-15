from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode

from schemas.state import AgentState
from agents.supervisor import supervisor_node, AGENT_TOOLS

MAX_ITERATIONS = 3


def should_continue(state: AgentState) -> str:
    """Gate: keep looping if supervisor made tool calls and hasn't hit the limit."""
    last = state["messages"][-1]
    has_tool_calls = bool(getattr(last, "tool_calls", None))
    under_limit = state.get("iterations", 0) < MAX_ITERATIONS
    return "tools" if (has_tool_calls and under_limit) else END


def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    graph.add_node("supervisor", supervisor_node)
    graph.add_node("tools", ToolNode(AGENT_TOOLS))  # executes tool_calls, appends ToolMessages

    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges("supervisor", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "supervisor")  # results go back → loop

    return graph.compile()


compiled_graph = build_graph()
