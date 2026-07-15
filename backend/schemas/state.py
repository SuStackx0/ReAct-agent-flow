from typing import Annotated
from langgraph.graph import MessagesState

# MessagesState gives us messages: Annotated[list[BaseMessage], add_messages]
# add_messages reducer appends each new message rather than overwriting the list —
# essential for the ReAct loop where every tool result must be visible to the supervisor.

class AgentState(MessagesState):
    iterations: int   # how many times supervisor has run; gate at MAX_ITERATIONS
