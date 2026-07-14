from langgraph.graph import StateGraph, START, END

from backend.schemas.state import GraphState
from backend.agents.supervisor import supervisor_node
from backend.agents.research import research_node
from backend.agents.coding import coding_node
from backend.agents.summarizer import summarizer_node
from backend.agents.critic import critic_node


def route_after_supervisor(state: GraphState) -> list[str]:
    """Conditional edge: returns the list of nodes to run next."""
    return state["agents_to_run"]


def route_after_workers(state: GraphState) -> str:
    """After parallel workers finish, always go to critic."""
    return "critic"


def build_graph() -> StateGraph:
    graph = StateGraph(GraphState)

    # register every node with a name and its function
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("research", research_node)
    graph.add_node("coding", coding_node)
    graph.add_node("summarizer", summarizer_node)
    graph.add_node("critic", critic_node)

    # fixed edge: always start at supervisor
    graph.add_edge(START, "supervisor")

    # conditional edge: supervisor returns which agents to run
    # LangGraph sees a list → runs them all in parallel
    graph.add_conditional_edges(
        "supervisor",
        route_after_supervisor,
        {
            "research": "research",
            "coding": "coding",
            "summarizer": "summarizer",
            "critic": "critic",
        },
    )

    # each worker feeds into critic when done
    graph.add_edge("research", "critic")
    graph.add_edge("coding", "critic")
    graph.add_edge("summarizer", "critic")

    # critic is always the final step
    graph.add_edge("critic", END)

    return graph.compile()


# single compiled graph instance — imported by services
compiled_graph = build_graph()
