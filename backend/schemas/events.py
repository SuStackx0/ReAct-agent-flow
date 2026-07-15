from pydantic import BaseModel
from typing import Literal, Optional

AgentName = Literal["supervisor", "research", "coding", "summarizer", "critic"]
EventType = Literal["agent_start", "agent_done", "agent_error", "tool_call", "final_answer"]

class AgentEvent(BaseModel):
    event: EventType
    agent: AgentName
    message: Optional[str] = None   # output or error text
    duration_ms: Optional[int] = None
