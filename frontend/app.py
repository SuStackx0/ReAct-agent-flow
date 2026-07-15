import asyncio
import json
import time
import websockets
import streamlit as st

BACKEND_WS = "ws://backend:8000/ws"
AGENTS = ["supervisor", "research", "coding", "summarizer", "critic"]

STATE_COLORS = {
    "waiting": "#3a3a3a",
    "running": "#b45309",
    "done":    "#15803d",
    "error":   "#b91c1c",
}
STATE_LABELS = {
    "waiting": "waiting",
    "running": "running",
    "done":    "done",
    "error":   "error",
}

st.set_page_config(page_title="Multi-Agent System", layout="wide", page_icon="🤖")

st.markdown("""
<style>
    body, .stApp { background-color: #0f0f0f; color: #e5e5e5; }
    .agent-card {
        border-radius: 8px; padding: 14px 16px; margin-bottom: 8px;
        font-family: monospace; font-size: 0.85rem;
    }
    .log-box {
        background: #1a1a1a; border: 1px solid #2a2a2a; border-radius: 8px;
        padding: 14px; font-family: monospace; font-size: 0.8rem; color: #a3a3a3;
        max-height: 300px; overflow-y: auto; white-space: pre-wrap;
    }
    .final-box {
        background: #0d1f12; border: 1px solid #15803d; border-radius: 8px;
        padding: 18px; font-size: 0.92rem; line-height: 1.6; color: #d1fae5;
    }
    .iter-badge {
        background: #1e293b; border: 1px solid #334155; border-radius: 4px;
        padding: 2px 8px; font-size: 0.75rem; color: #94a3b8; font-family: monospace;
    }
    h1 { color: #e5e5e5 !important; }
    .sub { color: #6b7280; font-size: 0.85rem; margin-top: -12px; margin-bottom: 24px; }
</style>
""", unsafe_allow_html=True)

st.markdown("# Multi-Agent System")
st.markdown(
    '<p class="sub">ReAct loop — Supervisor reasons over tool results until satisfied'
    " · max 3 iterations · llama3.1:8b via Ollama</p>",
    unsafe_allow_html=True,
)

query = st.chat_input("Ask anything — supervisor will reason, delegate, and iterate")

if query:
    col_agents, col_right = st.columns([1, 2], gap="large")

    with col_agents:
        st.markdown("#### Agent Status")
        card_slots = {agent: st.empty() for agent in AGENTS}
        iter_slot = st.empty()

    with col_right:
        st.markdown("#### Execution Log")
        log_slot = st.empty()
        st.markdown("#### Final Answer")
        answer_slot = st.empty()

    agent_states: dict[str, str] = {a: "waiting" for a in AGENTS}
    agent_durations: dict[str, int] = {}
    logs: list[str] = []
    iteration = [0]   # list so stream() can mutate it without nonlocal

    def ts() -> str:
        return time.strftime("%H:%M:%S")

    def render_card(agent: str) -> None:
        state = agent_states[agent]
        color = STATE_COLORS[state]
        label = STATE_LABELS[state]
        dur = f"{agent_durations[agent]}ms" if agent in agent_durations else ""
        card_slots[agent].markdown(
            f'<div class="agent-card" style="background:{color}20;border:1px solid {color};">'
            f"<b>{agent}</b>&nbsp;&nbsp;"
            f'<span style="color:{color}">{label}</span>'
            f'<span style="float:right;color:#6b7280">{dur}</span></div>',
            unsafe_allow_html=True,
        )

    def render_logs() -> None:
        log_slot.markdown(
            f'<div class="log-box">{chr(10).join(logs[-40:])}</div>',
            unsafe_allow_html=True,
        )

    def render_iteration() -> None:
        iter_slot.markdown(
            f'<div class="iter-badge">iteration {iteration[0]} / 3</div>',
            unsafe_allow_html=True,
        )

    for agent in AGENTS:
        render_card(agent)
    render_logs()
    render_iteration()

    async def stream() -> None:
        async with websockets.connect(BACKEND_WS) as ws:
            await ws.send(json.dumps({"message": query}))
            async for raw in ws:
                event = json.loads(raw)
                etype = event["event"]
                agent = event["agent"]
                message = event.get("message") or ""
                duration = event.get("duration_ms")

                if etype == "agent_start":
                    agent_states[agent] = "running"
                    if agent == "supervisor":
                        iteration[0] += 1
                        render_iteration()
                        logs.append(f"[{ts()}] ── iteration {iteration[0]} ──")
                    logs.append(f"[{ts()}] {agent} started")

                elif etype == "agent_done":
                    agent_states[agent] = "done"
                    if duration:
                        agent_durations[agent] = duration
                    preview = message[:100].replace("\n", " ")
                    suffix = f" | {preview}" if preview else ""
                    logs.append(f"[{ts()}] {agent} done ({duration}ms){suffix}")

                elif etype == "agent_error":
                    agent_states[agent] = "error"
                    logs.append(f"[{ts()}] {agent} ERROR: {message}")

                elif etype == "tool_call":
                    logs.append(f"[{ts()}] supervisor → {message}")

                elif etype == "final_answer":
                    answer_slot.markdown(
                        f'<div class="final-box">{message}</div>',
                        unsafe_allow_html=True,
                    )
                    logs.append(f"[{ts()}] final answer delivered")
                    break

                render_card(agent)
                render_logs()

    asyncio.run(stream())
