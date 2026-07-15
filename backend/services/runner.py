import time
from typing import AsyncGenerator
from graph.graph import compiled_graph
from schemas.events import AgentEvent
from schemas.state import GraphState

TRACKED_NODES = {"supervisor", "research", "coding", "summarizer", "critic"}


async def run_graph(user_input: str) -> AsyncGenerator[AgentEvent, None]:
    initial_state: GraphState = {
        "user_input": user_input,
        "agents_to_run": [],
        "delegations": [],
        "research_output": None,
        "coding_output": None,
        "summarizer_output": None,
        "critic_output": None,
        "final_answer": None,
        "errors": [],
    }

    start_times: dict[str, float] = {}

    async for event in compiled_graph.astream_events(initial_state, version="v2"):
        event_type = event["event"]
        node_name = event.get("name", "")

        if node_name not in TRACKED_NODES:
            continue

        if event_type == "on_chain_start":
            start_times[node_name] = time.time()
            yield AgentEvent(event="agent_start", agent=node_name)

        elif event_type == "on_chain_end":
            elapsed = time.time() - start_times.get(node_name, time.time())
            duration_ms = int(elapsed * 1000)
            output = event.get("data", {}).get("output", {})
            message = _extract_message(node_name, output)

            # emit one tool_call event per delegation before agent_done
            if node_name == "supervisor":
                for delegated_agent in output.get("delegations", []):
                    yield AgentEvent(
                        event="tool_call",
                        agent="supervisor",
                        message=f"delegate_to_{delegated_agent}",
                    )

            yield AgentEvent(
                event="agent_done",
                agent=node_name,
                message=message,
                duration_ms=duration_ms,
            )

            if node_name == "critic" and message:
                yield AgentEvent(event="final_answer", agent="critic", message=message)

        elif event_type == "on_chain_error":
            yield AgentEvent(
                event="agent_error",
                agent=node_name,
                message=str(event.get("data", {}).get("error", "unknown error")),
            )


def _extract_message(node_name: str, output: dict) -> str | None:
    key_map = {
        "supervisor": "delegations",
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
