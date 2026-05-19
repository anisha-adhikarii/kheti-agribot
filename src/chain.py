"""
src/chain.py
────────────
Assembles the RAG chain:

    User question
        │
        ▼
    Qdrant retriever  ──► top-k chunks
        │
        ▼
    Prompt template   ──► formats context + question
        │
        ▼
    Gemini LLM        ──► final answer
"""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from src.llm import get_llm
from src.prompt import get_prompt
from src.vector_store import get_retriever


def _format_docs(docs) -> str:
    """Concatenate retrieved chunks into a single context string."""
    return "\n\n---\n\n".join(
        f"[Source: {d.metadata.get('source', 'unknown')}, "
        f"Page: {d.metadata.get('page', '?')}]\n{d.page_content}"
        for d in docs
    )


def build_rag_chain():
    """
    Build and return the LCEL RAG chain.

    Returns:
        A runnable chain that accepts {"question": str}
        and returns the answer as a plain string.
    """
    retriever = get_retriever()
    prompt    = get_prompt()
    llm       = get_llm()

    chain = (
        {
            "context":  retriever | _format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain
