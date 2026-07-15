import os
from langchain_ollama import ChatOllama

def get_llm() -> ChatOllama:
    return ChatOllama(
        model=os.getenv("MODEL", "qwen3:4b"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.3,   # low = more deterministic, better for structured agent output
    )



