from langchain_core.messages import HumanMessage
from backend.models.llm import get_llm
from backend.schemas.state import GraphState

SUPERVISOR_PROMPT = """You are a supervisor that routes tasks to specialist agents.

Available agents:
- research: for factual questions, explanations, comparisons
- coding: for writing, debugging, or explaining code
- summarizer: for condensing or merging information
- critic: for reviewing, checking mistakes, improving clarity

User request: {user_input}

Which agents are needed? Reply with ONLY a comma-separated list of agent names.
Example: research,summarizer
Do not explain. Do not add punctuation. Just the names."""


async def supervisor_node(state: GraphState) -> dict:
    llm = get_llm()
    prompt = SUPERVISOR_PROMPT.format(user_input=state["user_input"])

    response = await llm.ainvoke([HumanMessage(content=prompt)])
    raw = response.content.strip().lower()

    # parse "research,summarizer" → ["research", "summarizer"]
    valid = {"research", "coding", "summarizer", "critic"}
    agents_to_run = [a.strip() for a in raw.split(",") if a.strip() in valid]

    # always include critic as a final review step
    if "critic" not in agents_to_run:
        agents_to_run.append("critic")

    return {"agents_to_run": agents_to_run}
