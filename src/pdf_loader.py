"""
src/pdf_loader.py
─────────────────
Responsible for discovering and loading all PDF files from a directory.
Returns a flat list of LangChain Document objects, each carrying the raw
page text plus metadata (source file path, page number).
"""

import os
from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document


def load_pdfs(pdf_dir: str) -> List[Document]:
    """
    Walk *pdf_dir*, load every .pdf file found, and return all pages
    as a single list of Documents.

    Args:
        pdf_dir: Path to the folder that contains agricultural PDF files.

    Returns:
        List of Document objects.  Each Document holds:
            - page_content : raw text of one page
            - metadata     : {"source": "<file path>", "page": <int>}

    Raises:
        FileNotFoundError: if *pdf_dir* does not exist.
        ValueError:        if no PDF files are found inside *pdf_dir*.
    """
    pdf_dir_path = Path(pdf_dir)

    if not pdf_dir_path.exists():
        raise FileNotFoundError(f"PDF directory not found: {pdf_dir}")

    pdf_files = sorted(pdf_dir_path.glob("**/*.pdf"))   # recursive search

    if not pdf_files:
        raise ValueError(f"No PDF files found in: {pdf_dir}")

    all_documents: List[Document] = []

    for pdf_path in pdf_files:
        print(f"  Loading: {pdf_path.name}")
        loader = PyPDFLoader(str(pdf_path))
        pages  = loader.load()                 # one Document per page

        # Normalise the source key to a plain filename for readability
        for doc in pages:
            doc.metadata["source"] = pdf_path.name

        all_documents.extend(pages)
        print(f"    → {len(pages)} page(s) loaded")

    print(f"\n✔ Total pages loaded: {len(all_documents)} "
          f"from {len(pdf_files)} file(s)\n")

    return all_documents
