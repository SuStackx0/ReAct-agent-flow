from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from models.llm import get_llm


@tool("summarizer")
async def summarizer(content: str) -> str:
    """Merge and condense multiple pieces of information into one clear answer."""
    llm = get_llm()
    response = await llm.ainvoke([
        HumanMessage(content=f"You are a summarizer. Merge this into one concise answer under 150 words.\n\n{content}")
    ])
    return response.content.strip()
