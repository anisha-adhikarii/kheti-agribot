"""
api/schemas.py
──────────────
Pydantic models for all API request and response bodies.
"""

from pydantic import BaseModel, Field


# ── Ingest ─────────────────────────────────────────────────────────────────────

class IngestRequest(BaseModel):
    chunk_size: int    = Field(default=1000, ge=100,  le=4000, description="Characters per chunk")
    chunk_overlap: int = Field(default=150,  ge=0,    le=1000, description="Overlap between chunks")


class IngestResponse(BaseModel):
    message:     str
    files:       list[str]
    total_pages: int
    total_chunks: int
    elapsed_sec: float


# ── Chat ───────────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User's agriculture question")


class ChatResponse(BaseModel):
    answer:  str
    sources: list[str]   # source filenames used to answer
