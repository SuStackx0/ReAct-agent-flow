from langchain_core.messages import HumanMessage
from backend.models.llm import get_llm
from backend.schemas.state import GraphState

RESEARCH_PROMPT = """You are a research agent. Provide concise, factual information.
Keep your response under 200 words. No fluff.

Task: {user_input}"""


async def research_node(state: GraphState) -> dict:
    llm = get_llm()
    prompt = RESEARCH_PROMPT.format(user_input=state["user_input"])
    response = await llm.ainvoke([HumanMessage(content=prompt)])
    return {"research_output": response.content.strip()}
