"""
api/routes/ingest_route.py
──────────────────────────
POST /ingest
  - Accepts one  PDF file
  - Accepts chunk_size and chunk_overlap as form fields
  - Runs the full ingestion pipeline
  - Returns stats
"""

import shutil
import time
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from api.schemas import IngestResponse
from src.vector_store import upsert_documents

router = APIRouter()

UPLOAD_DIR = Path("data/pdfs")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@router.post("/ingest", response_model=IngestResponse)
async def ingest_pdfs(
    file: UploadFile = File(..., description="Upload a PDF file"),
    chunk_size: int    = Form(default=1000),
    chunk_overlap: int = Form(default=150),
):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail=f"'{file.filename}' is not a PDF.")

    start = time.time()

    # Save only the uploaded file
    dest = UPLOAD_DIR / file.filename
    with open(dest, "wb") as out:
        shutil.copyfileobj(file.file, out)

    # Load ONLY this file — not the whole folder
    try:
        loader = PyPDFLoader(str(dest))
        documents = loader.load()
        for doc in documents:
            doc.metadata["source"] = file.filename
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PDF loading failed: {e}")

    # Split
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "! ", "? ", ", ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = idx

    # Embed & store
    try:
        upsert_documents(chunks)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Qdrant upsert failed: {e}")

    return IngestResponse(
        message=f"Successfully ingested '{file.filename}'.",
        files=[file.filename],
        total_pages=len(documents),
        total_chunks=len(chunks),
        elapsed_sec=round(time.time() - start, 2),
    )