from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from pydantic import BaseModel
from models.llm import get_llm
from schemas.state import GraphState


class _NoArgs(BaseModel):
    pass


@tool("delegate_to_research", args_schema=_NoArgs)
def delegate_to_research() -> str:
    """Delegate fact-finding, explanation, or comparison work to the Research agent."""
    return ""


@tool("delegate_to_coding", args_schema=_NoArgs)
def delegate_to_coding() -> str:
    """Delegate code writing, debugging, or code explanation to the Coding agent."""
    return ""


@tool("delegate_to_summarizer", args_schema=_NoArgs)
def delegate_to_summarizer() -> str:
    """Delegate merging or condensing of multiple outputs to the Summarizer agent."""
    return ""


@tool("delegate_to_critic", args_schema=_NoArgs)
def delegate_to_critic() -> str:
    """Delegate review, mistake-checking, or clarity improvement to the Critic agent."""
    return ""


DELEGATION_TOOLS = [
    delegate_to_research,
    delegate_to_coding,
    delegate_to_summarizer,
    delegate_to_critic,
]

TOOL_TO_AGENT = {
    "delegate_to_research": "research",
    "delegate_to_coding": "coding",
    "delegate_to_summarizer": "summarizer",
    "delegate_to_critic": "critic",
}

SUPERVISOR_PROMPT = """You are a supervisor that delegates tasks to specialist agents using tools.

Available delegation tools:
- delegate_to_research: for factual questions, explanations, comparisons
- delegate_to_coding: for writing, debugging, or explaining code
- delegate_to_summarizer: for condensing or merging multiple outputs
- delegate_to_critic: for reviewing mistakes or improving clarity

User request: {user_input}

Call only the tools you need. Do not over-delegate."""


async def supervisor_node(state: GraphState) -> dict:
    llm = get_llm()
    bound = llm.bind_tools(DELEGATION_TOOLS)
    prompt = SUPERVISOR_PROMPT.format(user_input=state["user_input"])

    response = await bound.ainvoke([HumanMessage(content=prompt)])

    # deduplicate and filter to recognised tools only — order preserved
    seen: set[str] = set()
    delegations: list[str] = []
    for call in response.tool_calls:
        agent = TOOL_TO_AGENT.get(call["name"])
        if agent and agent not in seen:
            seen.add(agent)
            delegations.append(agent)

    # fallback: if the model made no tool calls, default to research + summarizer
    if not delegations:
        delegations = ["research", "summarizer"]

    return {"agents_to_run": delegations, "delegations": delegations}
