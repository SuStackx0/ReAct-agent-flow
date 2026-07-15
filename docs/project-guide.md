# Multi-Agent Tool-Calling Playground

This project is a small, local demonstration of a supervisor-based multi-agent
system. It prioritizes visible orchestration over answer quality: one Ollama
model is shared by all agents, LangGraph coordinates the workflow, and the UI
streams each decision as it occurs.

See [architecture.md](architecture.md) for the system and sequence diagrams.

## Run It

```bash
docker compose up --build
```

Open `http://localhost:8501`. Docker starts Ollama, pulls the model named by
`MODEL` when needed, starts FastAPI on port 8000, and starts the Streamlit UI.
Use `.env` to change the model, for example `MODEL=qwen3:4b`.

## The Important Idea: Tool Calls, Not Text Parsing

The Supervisor no longer asks the model to print a string such as
`research,coding` and then splits that string in Python. That pattern is
fragile: a model can add prose, misspell an agent name, or change formatting.

Instead, `backend/agents/supervisor.py` binds named tools to the Ollama chat
model:

- `delegate_to_research`
- `delegate_to_coding`
- `delegate_to_summarizer`
- `delegate_to_critic`

When the Supervisor invokes the model, Ollama returns a structured
`AIMessage.tool_calls` list. Each entry contains a tool name and call id. The
Supervisor maps only recognised tool names to graph worker names, preserves
their order, and removes duplicates. No natural-language route selection is
parsed.

The tools are intentionally lightweight: they describe a delegation decision;
LangGraph performs the actual worker execution. That separation makes it easy
to see the difference between an LLM choosing an action and an orchestrator
carrying it out.

## Runtime Flow

1. The browser sends the question to FastAPI over a WebSocket.
2. The graph starts the Supervisor.
3. The Supervisor calls Ollama with the delegation tools bound.
4. Ollama returns native tool calls, such as `delegate_to_research` and
   `delegate_to_coding`.
5. LangGraph routes the corresponding Research and Coding nodes in parallel.
6. The runner emits a `tool_call` event before worker-start events, so the UI
   log shows exactly what the Supervisor delegated.
7. When all selected workers finish, Critic reviews the available output and
   creates the final answer.
8. The runner emits `final_answer`; the UI renders it in the final-answer
   panel.

Critic is deliberately mandatory. This gives every run the same teaching
shape—decision, delegation, worker execution, review, answer—even if the
Supervisor chooses no specialist worker. The Supervisor may still call the
Critic tool to make that decision visible, but the graph does not allow Critic
to run alongside worker nodes.

## Why LangGraph Is Used

LangGraph represents the workflow as named nodes and edges. `supervisor` is
the entry node. Conditional edges create parallel paths for Research, Coding,
and Summarizer based on native tool calls. Static edges make Critic a join node
and the final step. This expresses coordination independently from prompt
content, which is a core agent-system design principle.

## Live Events

`backend/services/runner.py` consumes LangGraph's event stream and translates
it into small WebSocket messages:

- `agent_start`
- `tool_call`
- `agent_done`
- `agent_error`
- `final_answer`

The frontend does not poll. It updates agent cards, duration labels, and the
execution log from this event stream. `tool_call` is the key learning signal:
it proves the main agent made a structured delegation request before a worker
is run.

## Files to Explore

- `backend/agents/supervisor.py` — tool definitions and native tool-call to
  route conversion.
- `backend/graph/graph.py` — parallel worker routing and the mandatory Critic
  join.
- `backend/services/runner.py` — graph-event to WebSocket-event translation.
- `backend/schemas/state.py` — shared state passed among LangGraph nodes.
- `frontend/app.py` — live event rendering and the delegation log.

## Limits of This Learning Project

The single local model supplies every role, so agent specialisation comes from
prompts rather than separate models. It does not execute arbitrary code or
external tools, persist conversations, retry failed agents, or evaluate answer
quality. Those are useful production extensions, but are intentionally outside
the scope of this visual learning playground.
