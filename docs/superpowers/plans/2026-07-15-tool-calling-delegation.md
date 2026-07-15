# Tool-Calling Delegation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the supervisor's comma-separated LLM output parsing with native Ollama tool calls that visibly delegate work to LangGraph subagents.

**Architecture:** `supervisor_node` binds four no-op delegation tools to the shared `ChatOllama` client and converts `AIMessage.tool_calls` into graph routes. The runner emits each delegation before LangGraph starts workers; Critic remains an unconditional final node.

**Tech Stack:** Python 3, FastAPI, LangGraph, LangChain Core, langchain-ollama, pytest.

## Global Constraints

- Keep the shared, configurable Ollama model returned by `get_llm()`.
- Do not parse natural-language agent lists from an LLM response.
- Use four named delegation tools: research, coding, summarizer, and critic.
- Preserve parallel execution of selected non-critic workers.
- Critic always runs after selected workers and emits the only final answer.
- Do not change the user's existing uncommitted edits to `task.txt`, `frontend/app.py`, or whitespace in `backend/models/llm.py`.

---

### Task 1: Supervisor Tool-Call Routing

**Files:**
- Create: `backend/tests/test_supervisor.py`
- Modify: `backend/agents/supervisor.py`
- Modify: `backend/schemas/state.py`

**Interfaces:**
- Consumes: `AIMessage.tool_calls`, a list of mappings containing `name` and `id`.
- Produces: `supervisor_node(state) -> {"agents_to_run": list[str], "delegations": list[str]}`.

- [ ] **Step 1: Write failing tests**

```python
@pytest.mark.asyncio
async def test_supervisor_routes_native_tool_calls(monkeypatch):
    monkeypatch.setattr(supervisor, "get_llm", lambda: FakeLlm([
        {"name": "delegate_to_research", "id": "call-1", "args": {}},
        {"name": "delegate_to_coding", "id": "call-2", "args": {}},
    ]))
    result = await supervisor.supervisor_node(make_state())
    assert result["agents_to_run"] == ["research", "coding"]
    assert result["delegations"] == ["research", "coding"]
```

- [ ] **Step 2: Verify red**

Run: `PYTHONPATH=backend pytest backend/tests/test_supervisor.py -q`

Expected: FAIL because `delegations` and native tool-call routing are absent.

- [ ] **Step 3: Implement minimally**

```python
response = await get_llm().bind_tools(DELEGATION_TOOLS).ainvoke(messages)
delegations = [TOOL_TO_AGENT[call["name"]] for call in response.tool_calls if call["name"] in TOOL_TO_AGENT]
return {"agents_to_run": delegations, "delegations": delegations}
```

- [ ] **Step 4: Verify green**

Run: `PYTHONPATH=backend pytest backend/tests/test_supervisor.py -q`

Expected: PASS.

### Task 2: Deterministic Critic Finish and Delegation Events

**Files:**
- Create: `backend/tests/test_runner.py`
- Modify: `backend/graph/graph.py`
- Modify: `backend/services/runner.py`
- Modify: `backend/schemas/events.py`

**Interfaces:**
- Consumes: `GraphState.agents_to_run` and `GraphState.delegations`.
- Produces: `AgentEvent(event="tool_call", agent="supervisor", message="delegate_to_<agent>")` before worker start events.

- [ ] **Step 1: Write failing tests**

```python
def test_route_after_supervisor_excludes_critic():
    assert route_after_supervisor({"agents_to_run": ["research", "critic"]}) == ["research"]

@pytest.mark.asyncio
async def test_runner_emits_delegation_before_agent_start(monkeypatch):
    events = [event async for event in run_graph("question")]
    assert [event.event for event in events[:2]] == ["tool_call", "agent_start"]
```

- [ ] **Step 2: Verify red**

Run: `PYTHONPATH=backend pytest backend/tests/test_runner.py -q`

Expected: FAIL because Critic can be routed in parallel and `tool_call` is not an event type.

- [ ] **Step 3: Implement minimally**

```python
def route_after_supervisor(state):
    return [agent for agent in state["agents_to_run"] if agent != "critic"]

for agent in state["delegations"]:
    yield AgentEvent(event="tool_call", agent="supervisor", message=f"delegate_to_{agent}")
```

- [ ] **Step 4: Verify green**

Run: `PYTHONPATH=backend pytest backend/tests/test_runner.py -q`

Expected: PASS.

### Task 3: UI Visibility and Project Documentation

**Files:**
- Modify: `frontend/app.py`
- Modify: `docs/architecture.md`
- Create: `docs/project-guide.md`

**Interfaces:**
- Consumes: `tool_call` WebSocket events.
- Produces: a delegation log entry and documentation explaining the actual tool-calling flow.

- [ ] **Step 1: Write a failing source-level test**

```python
def test_frontend_handles_tool_call_event():
    source = Path("frontend/app.py").read_text()
    assert 'etype == "tool_call"' in source
```

- [ ] **Step 2: Verify red**

Run: `pytest backend/tests/test_frontend_source.py -q`

Expected: FAIL because the frontend ignores tool-call events.

- [ ] **Step 3: Implement minimally**

```python
elif etype == "tool_call":
    logs.append(f"[{ts()}] supervisor tool call: {message}")
```

- [ ] **Step 4: Verify green and full suite**

Run: `PYTHONPATH=backend pytest backend/tests -q`

Expected: PASS.
