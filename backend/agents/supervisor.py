from langchain_core.messages import SystemMessage
from agents.research import research
from agents.coding import coding
from agents.summarizer import summarizer
from agents.critic import critic
from models.llm import get_llm
from schemas.state import AgentState

AGENT_TOOLS = [research, coding, summarizer, critic]

SYSTEM_PROMPT = """You are a supervisor agent that answers questions by delegating to specialist tools.

Available tools:
- research(query): factual questions, explanations, comparisons
- coding(task): writing, debugging, or explaining code
- summarizer(content): merge or condense multiple outputs into one answer
- critic(draft): review and improve a draft for mistakes and clarity

Rules:
- ALWAYS use the tool calling interface to invoke tools. Never write tool calls as JSON text.
- You have a maximum of 3 iterations. Be efficient.
- When you have enough information, respond with a plain text final answer and NO tool calls.
- Your final answer must be natural language — never raw JSON, never a tool call format.

Strategy:
1. Iteration 1: call the tools needed to gather information. Do NOT call critic on iteration 1 — there are no results to review yet.
2. Iteration 2: review results, call summarizer or critic if needed, or give final answer. Only call critic on iteration 2 or later, after you have actual tool results to review.
3. Iteration 3 (if reached): you MUST give a plain text final answer — no more tool calls."""


async def supervisor_node(state: AgentState) -> dict:
    llm = get_llm()
    bound = llm.bind_tools(AGENT_TOOLS)

    # prepend system prompt — supervisor sees the full message history every iteration
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    response = await bound.ainvoke(messages)

    return {
        "messages": [response],
        "iterations": state.get("iterations", 0) + 1,
    }
