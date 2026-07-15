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

Strategy:
1. Call the tools you need to gather information.
2. Once you have enough, write a final comprehensive answer as plain text — no tool calls.
3. You have a maximum of 3 iterations. Be efficient: gather first, then synthesize.

When you are satisfied with the information, stop calling tools and return your final answer directly."""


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
