import time
from typing import AsyncGenerator
from backend.graph.graph import compiled_graph
from backend.schemas.events import AgentEvent
from backend.schemas.state import GraphState

# nodes we care about — ignore LangGraph's internal chain wrappers
TRACKED_NODES = {"supervisor", "research", "coding", "summarizer", "critic"}


async def run_graph(user_input: str) -> AsyncGenerator[AgentEvent, None]:
    """
    Runs the compiled LangGraph and yields AgentEvents as each node
    starts and finishes. The WebSocket handler iterates this generator.
    """
    initial_state: GraphState = {
        "user_input": user_input,
        "agents_to_run": [],
        "research_output": None,
        "coding_output": None,
        "summarizer_output": None,
        "critic_output": None,
        "final_answer": None,
        "errors": [],
    }

    # track start times so we can compute duration per agent
    start_times: dict[str, float] = {}

    # astream_events yields a stream of dicts — each has "event" and "name" keys
    async for event in compiled_graph.astream_events(initial_state, version="v2"):
        event_type = event["event"]   # e.g. "on_chain_start", "on_chain_end"
        node_name = event.get("name", "")

        if node_name not in TRACKED_NODES:
            continue  # skip internal LangGraph wrapper events

        if event_type == "on_chain_start":
            start_times[node_name] = time.time()
            yield AgentEvent(event="agent_start", agent=node_name)

        elif event_type == "on_chain_end":
            elapsed = time.time() - start_times.get(node_name, time.time())
            duration_ms = int(elapsed * 1000)

            output = event.get("data", {}).get("output", {})
            message = _extract_message(node_name, output)

            yield AgentEvent(
                event="agent_done",
                agent=node_name,
                message=message,
                duration_ms=duration_ms,
            )

            # when critic finishes, also emit the final answer as a separate event
            if node_name == "critic" and message:
                yield AgentEvent(
                    event="final_answer",
                    agent="critic",
                    message=message,
                )

        elif event_type == "on_chain_error":
            yield AgentEvent(
                event="agent_error",
                agent=node_name,
                message=str(event.get("data", {}).get("error", "unknown error")),
            )


def _extract_message(node_name: str, output: dict) -> str | None:
    """Pull the relevant output string from the node's state update."""
    key_map = {
        "supervisor": "agents_to_run",
        "research": "research_output",
        "coding": "coding_output",
        "summarizer": "summarizer_output",
        "critic": "final_answer",
    }
    key = key_map.get(node_name)
    if not key:
        return None
    value = output.get(key)
    if isinstance(value, list):
        return ", ".join(value)
    return value
