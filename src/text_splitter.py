"""
src/text_splitter.py
────────────────────
Splits a list of raw Documents into smaller, overlapping chunks so that
each chunk fits comfortably inside an LLM's context window and can be
meaningfully matched against a user query.

Strategy: RecursiveCharacterTextSplitter
  • Tries to split on paragraph breaks → sentences → words → characters
  • Keeps agricultural terms and multi-sentence context together
  • Overlap ensures no information is lost at chunk boundaries
"""

from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_SIZE, CHUNK_OVERLAP


def split_documents(documents: List[Document]) -> List[Document]:
    """
    Split *documents* into overlapping text chunks.

    Args:
        documents: Raw Document objects returned by pdf_loader.load_pdfs().

    Returns:
        List of chunked Document objects.  Each chunk inherits the metadata
        of its parent page and gets an additional "chunk_id" key.

    Raises:
        ValueError: if *documents* is empty.
    """
    if not documents:
        raise ValueError("No documents provided for splitting.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        # Ordered list of separators — tries each in turn
        separators=["\n\n", "\n", ". ", "! ", "? ", ", ", " ", ""],
        length_function=len,
        is_separator_regex=False,
    )

    chunks = splitter.split_documents(documents)

    # Tag every chunk with a stable ID for traceability
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = idx

    print(f"✔ Splitting complete: {len(documents)} page(s) "
          f"→ {len(chunks)} chunk(s) "
          f"(size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})\n")

    return chunks
