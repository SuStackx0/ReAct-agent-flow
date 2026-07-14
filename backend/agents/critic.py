from langchain_core.messages import HumanMessage
from backend.models.llm import get_llm
from backend.schemas.state import GraphState

CRITIC_PROMPT = """You are a critic agent. Review the answer below for mistakes and clarity.
Fix issues and return the improved final answer only. No meta-commentary.

Original question: {user_input}

Draft answer:
{draft}"""


async def critic_node(state: GraphState) -> dict:
    llm = get_llm()

    # critic works on whatever is the best available output so far
    draft = (
        state.get("summarizer_output")
        or state.get("research_output")
        or state.get("coding_output")
        or "No output produced."
    )

    prompt = CRITIC_PROMPT.format(user_input=state["user_input"], draft=draft)
    response = await llm.ainvoke([HumanMessage(content=prompt)])

    final = response.content.strip()
    return {"critic_output": final, "final_answer": final}
