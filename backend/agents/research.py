from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from models.llm import get_llm


@tool("research")
async def research(query: str) -> str:
    """Research factual information, explanations, or comparisons. Returns concise notes."""
    llm = get_llm()
    response = await llm.ainvoke([
        HumanMessage(content=f"You are a research agent. Answer concisely in under 200 words.\n\n{query}")
    ])
    return response.content.strip()
