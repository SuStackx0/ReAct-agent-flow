from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from models.llm import get_llm


@tool("coding")
async def coding(task: str) -> str:
    """Write, debug, or explain code. Returns working code with minimal explanation."""
    llm = get_llm()
    response = await llm.ainvoke([
        HumanMessage(content=f"You are a coding agent. Write clean, working code.\n\n{task}")
    ])
    return response.content.strip()
