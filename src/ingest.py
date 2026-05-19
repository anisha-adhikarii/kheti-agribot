"""
src/ingest.py
─────────────
Orchestrates the full ingestion pipeline:

    PDF files  ──►  pdf_loader
                        │
                        ▼
                  text_splitter
                        │
                        ▼
               embeddings (HuggingFace)
                        │
                        ▼
               Qdrant vector store  ◄── done

Run directly:  python main.py --ingest
"""

import time

from config import PDF_DIR
from src.pdf_loader import load_pdfs
from src.text_splitter import split_documents
from src.vector_store import upsert_documents


def run_ingestion(pdf_dir: str = PDF_DIR) -> None:
    """
    Execute the end-to-end ingestion pipeline.

    Args:
        pdf_dir: Directory containing the source PDF files.
                 Defaults to the value set in config.py (PDF_DIR).
    """
    start = time.time()

    print("=" * 60)
    print("  Agriculture RAG — Ingestion Pipeline")
    print("=" * 60)

    # ── Step 1 : Load PDFs ─────────────────────────────────────────────────────
    print("\n[1/3] Loading PDFs …")
    documents = load_pdfs(pdf_dir)

    # ── Step 2 : Chunk text ────────────────────────────────────────────────────
    print("[2/3] Splitting documents into chunks …")
    chunks = split_documents(documents)

    # ── Step 3 : Embed & store in Qdrant ──────────────────────────────────────
    print("[3/3] Embedding chunks and upserting to Qdrant …")
    upsert_documents(chunks)

    elapsed = time.time() - start
    print("=" * 60)
    print(f"  ✅ Ingestion complete in {elapsed:.1f}s")
    print(f"     PDFs processed : {pdf_dir}")
    print(f"     Chunks stored  : {len(chunks)}")
    print("=" * 60)
