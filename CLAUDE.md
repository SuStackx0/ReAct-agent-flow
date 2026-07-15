# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Running the Project

```bash
docker compose up --build   # first run pulls the Ollama model (~4.7 GB for llama3.1:8b)
```

Frontend: `http://localhost:8501` — Streamlit UI
Backend:  `http://localhost:8000` — FastAPI + WebSocket
Ollama:   `http://localhost:11434` — LLM server

Model is configured via `.env` (`MODEL=llama3.1:8b`). The Ollama container pulls it automatically on first start.

## Running Tests

Tests live in `backend/tests/`. All imports are local so `PYTHONPATH` must point to `backend/`:

```bash
PYTHONPATH=backend pytest backend/tests/ -q          # full suite
PYTHONPATH=backend pytest backend/tests/test_supervisor.py -q   # single file
```

## Architecture

### The Core Design Decision: Tool Calling, Not Text Parsing

The Supervisor binds four named delegation tools to the LLM using `llm.bind_tools()`:

- `delegate_to_research`, `delegate_to_coding`, `delegate_to_summarizer`, `delegate_to_critic`

The LLM returns a structured `AIMessage.tool_calls` list. The supervisor maps recognised tool names to graph worker names — no string splitting, no prompt parsing. This is the central pattern the project demonstrates.

### Data Flow

```
WebSocket message (user input)
  → FastAPI /ws endpoint (api/main.py)
  → run_graph() generator (services/runner.py)
  → compiled LangGraph (graph/graph.py)
      → supervisor_node     binds tools, reads AIMessage.tool_calls → {agents_to_run, delegations}
      → parallel workers    research / coding / summarizer (whichever supervisor selected)
      → critic_node         always runs last, produces final_answer
  → AgentEvent stream back over WebSocket
  → Streamlit renders agent cards + log in real time
```

### LangGraph Wiring Rules

- `route_after_supervisor()` returns `agents_to_run` **excluding critic** — critic must never run in parallel with workers, only after them.
- Static edges from each worker to `critic` act as a join: LangGraph waits for all selected workers before starting critic.
- `compiled_graph` is a module-level singleton in `graph/graph.py` — import it, never rebuild it per-request.

### Event Types (schemas/events.py)

The runner translates LangGraph's internal event stream into five WebSocket message types:

| event            | when                                                                  |
| ---------------- | --------------------------------------------------------------------- |
| `tool_call`    | supervisor made a delegation decision — emitted before worker starts |
| `agent_start`  | a node began executing                                                |
| `agent_done`   | a node finished, includes`duration_ms`                              |
| `agent_error`  | a node raised an exception                                            |
| `final_answer` | critic finished — triggers UI final-answer panel                     |

### Shared State (schemas/state.py)

`GraphState` is a `TypedDict` passed through every node. `errors` uses `Annotated[list[str], operator.add]` — LangGraph merges parallel writes by appending, not overwriting. `delegations` records the supervisor's tool-call decisions for UI log display.

### Import Convention

Inside the Docker container `WORKDIR` is `/app` (contents of `backend/`), so all backend imports are local — `from models.llm import get_llm`, not `from backend.models.llm`. Running locally requires `cd backend` or `PYTHONPATH=backend`.

### Frontend (frontend/app.py)

Streamlit is synchronous. The WebSocket connection runs inside `asyncio.run(stream())` — a blocking call that holds until `final_answer` arrives or the connection drops. `st.empty()` placeholders are created before the stream starts and updated in-place per event.
