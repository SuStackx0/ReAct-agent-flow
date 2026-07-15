from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from models.llm import get_llm


@tool("critic")
async def critic(draft: str) -> str:
    """Review a draft answer for mistakes and clarity. Returns the improved version."""
    llm = get_llm()
    response = await llm.ainvoke([
        HumanMessage(content=f"You are a critic. Fix mistakes and improve clarity. Return only the improved answer.\n\n{draft}")
    ])
    return response.content.strip()
