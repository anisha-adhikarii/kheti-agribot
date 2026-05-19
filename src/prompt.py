"""
src/prompt.py
─────────────
Defines the RAG prompt template for the agriculture chatbot.
"""

from langchain_core.prompts import ChatPromptTemplate

SYSTEM_PROMPT = """You are an expert agricultural assistant. \
Answer the farmer's question using ONLY the context provided below. \
Be concise, practical, and use simple language. \
If the answer is not in the context, say: \
"I don't have enough information on that in my knowledge base."

Context:
{context}"""

HUMAN_PROMPT = "{question}"


def get_prompt() -> ChatPromptTemplate:
    """Return the agriculture RAG prompt template."""
    return ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human",  HUMAN_PROMPT),
    ])
