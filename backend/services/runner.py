import time
from typing import AsyncGenerator
from langchain_core.messages import HumanMessage
from graph.graph import compiled_graph
from schemas.events import AgentEvent
from schemas.state import AgentState

AGENT_TOOL_NAMES = {"research", "coding", "summarizer", "critic"}


async def run_graph(user_input: str) -> AsyncGenerator[AgentEvent, None]:
    initial_state: AgentState = {
        "messages": [HumanMessage(content=user_input)],
        "iterations": 0,
    }

    start_times: dict[str, float] = {}

    async for event in compiled_graph.astream_events(initial_state, version="v2"):
        etype = event["event"]
        name = event.get("name", "")

        # ── supervisor node ──────────────────────────────────────────────
        if name == "supervisor":
            if etype == "on_chain_start":
                start_times["supervisor"] = time.time()
                iteration = event.get("metadata", {}).get("checkpoint_ns", "")
                yield AgentEvent(event="agent_start", agent="supervisor",
                                 message=f"iteration {_iter_count(start_times)}")

            elif etype == "on_chain_end":
                duration_ms = _elapsed(start_times, "supervisor")
                output = event.get("data", {}).get("output", {})
                messages = output.get("messages", [])
                last = messages[-1] if messages else None

                if last and getattr(last, "tool_calls", None):
                    # supervisor is delegating — emit one tool_call event per call
                    for tc in last.tool_calls:
                        if tc["name"] in AGENT_TOOL_NAMES:
                            yield AgentEvent(event="tool_call", agent="supervisor",
                                             message=tc["name"])
                    yield AgentEvent(event="agent_done", agent="supervisor",
                                     duration_ms=duration_ms)
                else:
                    final = last.content.strip() if last else ""
                    # guard: if model returned JSON text instead of a real tool call,
                    # skip — the iteration limit will force a plain answer next round
                    if _looks_like_json_tool_call(final):
                        yield AgentEvent(event="agent_done", agent="supervisor",
                                         duration_ms=duration_ms)
                    else:
                        yield AgentEvent(event="agent_done", agent="supervisor",
                                         message=final, duration_ms=duration_ms)
                        yield AgentEvent(event="final_answer", agent="supervisor",
                                         message=final)

        # ── individual tool executions ───────────────────────────────────
        elif name in AGENT_TOOL_NAMES:
            if etype == "on_tool_start":
                start_times[name] = time.time()
                yield AgentEvent(event="agent_start", agent=name)

            elif etype == "on_tool_end":
                duration_ms = _elapsed(start_times, name)
                output = event.get("data", {}).get("output", "")
                preview = str(output)[:120] if output else ""
                yield AgentEvent(event="agent_done", agent=name,
                                 message=preview, duration_ms=duration_ms)

            elif etype == "on_tool_error":
                yield AgentEvent(event="agent_error", agent=name,
                                 message=str(event.get("data", {}).get("error", "")))


def _looks_like_json_tool_call(text: str) -> bool:
    """Returns True if the model accidentally returned a tool call as JSON text."""
    stripped = text.strip()
    return stripped.startswith("{") and ('"name"' in stripped or '"parameters"' in stripped)


def _elapsed(start_times: dict, name: str) -> int:
    return int((time.time() - start_times.get(name, time.time())) * 1000)


def _iter_count(start_times: dict) -> int:
    # count how many times supervisor has started
    return sum(1 for k in start_times if k == "supervisor")
