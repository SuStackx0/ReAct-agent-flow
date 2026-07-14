from langchain_core.messages import HumanMessage
from backend.models.llm import get_llm
from backend.schemas.state import GraphState

SUMMARIZER_PROMPT = """You are a summarizer agent. Merge the information below into one concise answer.
Keep it under 150 words.

Original question: {user_input}

Research notes:
{research_output}

Code output:
{coding_output}

Produce a single, clear, merged answer."""


async def summarizer_node(state: GraphState) -> dict:
    llm = get_llm()
    prompt = SUMMARIZER_PROMPT.format(
        user_input=state["user_input"],
        research_output=state.get("research_output") or "N/A",
        coding_output=state.get("coding_output") or "N/A",
    )
    response = await llm.ainvoke([HumanMessage(content=prompt)])
    return {"summarizer_output": response.content.strip()}
