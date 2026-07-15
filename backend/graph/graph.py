from langgraph.graph import StateGraph, START, END

from schemas.state import GraphState
from agents.supervisor import supervisor_node
from agents.research import research_node
from agents.coding import coding_node
from agents.summarizer import summarizer_node
from agents.critic import critic_node


def route_after_supervisor(state: GraphState) -> list[str]:
    """Run selected workers in parallel; Critic always runs after them."""
    return [agent for agent in state["agents_to_run"] if agent != "critic"]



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

    # conditional edge: native tool calls select worker nodes to run in parallel
    # LangGraph sees a list → runs them all in parallel
    graph.add_conditional_edges(
        "supervisor",
        route_after_supervisor,
        {
            "research": "research",
            "coding": "coding",
            "summarizer": "summarizer",
        },
    )

    # each worker feeds into critic when done
    # NOTE: no direct supervisor→critic edge — critic must wait for ALL selected
    # workers to finish. Direct edge would fire critic immediately after supervisor,
    # before workers complete. Fallback in supervisor_node guarantees at least one
    # worker always runs, so critic is always reachable.
    graph.add_edge("research", "critic")
    graph.add_edge("coding", "critic")
    graph.add_edge("summarizer", "critic")

    # critic is always the final step
    graph.add_edge("critic", END)

    return graph.compile()


# single compiled graph instance — imported by services
compiled_graph = build_graph()
