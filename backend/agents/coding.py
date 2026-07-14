from langchain_core.messages import HumanMessage
from backend.models.llm import get_llm
from backend.schemas.state import GraphState

CODING_PROMPT = """You are a coding agent. Write clean, working code.
Add a brief explanation only if necessary.

Task: {user_input}"""


async def coding_node(state: GraphState) -> dict:
    llm = get_llm()
    prompt = CODING_PROMPT.format(user_input=state["user_input"])
    response = await llm.ainvoke([HumanMessage(content=prompt)])
    return {"coding_output": response.content.strip()}
