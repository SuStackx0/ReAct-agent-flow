from typing import Annotated, Optional
from typing_extensions import TypedDict
import operator

class GraphState(TypedDict):
    user_input: str
    agents_to_run: list[str]             # supervisor selects through native tool calls
    delegations: list[str]               # ordered tool-call decisions for the UI
    research_output: Optional[str]
    coding_output: Optional[str]
    summarizer_output: Optional[str]
    critic_output: Optional[str]
    final_answer: Optional[str]
    errors: Annotated[list[str], operator.add]  # append-only across parallel node
    
    
    