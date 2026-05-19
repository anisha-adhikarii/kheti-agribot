"""
api/routes/chat_route.py
────────────────────────
POST /chat
  - Accepts a question
  - Retrieves relevant chunks from Qdrant
  - Returns answer + source filenames
"""

from fastapi import APIRouter, HTTPException

from api.schemas import ChatRequest, ChatResponse
from src.chain import build_rag_chain
from src.vector_store import get_vector_store

router = APIRouter()

# Build chain once at startup — reused for all requests
_chain = None


def get_chain():
    global _chain
    if _chain is None:
        _chain = build_rag_chain()
    return _chain


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    question = request.question.strip()

    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        chain = get_chain()

        # Get answer from RAG chain
        answer = chain.invoke(question)

        # Get source documents separately for citation
        retriever = get_vector_store().as_retriever(search_kwargs={"k": 5})
        source_docs = retriever.invoke(question)
        sources = list({
            doc.metadata.get("source", "unknown")
            for doc in source_docs
        })

    except RuntimeError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e) + " — call POST /ingest first."
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chain error: {e}")

    return ChatResponse(answer=answer, sources=sources)
