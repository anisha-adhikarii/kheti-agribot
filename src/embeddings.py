"""
src/embeddings.py
─────────────────
Creates and returns a reusable HuggingFace sentence-transformer embedding
model.  All other modules (ingest, retriever) import from here so the
same model instance and config are used everywhere.

Model default: sentence-transformers/all-MiniLM-L6-v2
  • 384-dimensional dense vectors
  • Fast, lightweight, strong semantic similarity
  • Works well for domain-specific text after fine-tuning (optional)
"""

from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings

from config import EMBEDDING_MODEL, EMBEDDING_DEVICE


@lru_cache(maxsize=1)
def get_embedding_model() -> HuggingFaceEmbeddings:
    """
    Build and cache the HuggingFace embedding model.

    The @lru_cache decorator ensures the heavy model is loaded from disk
    only once per process, even if multiple modules call this function.

    Returns:
        A LangChain-compatible HuggingFaceEmbeddings instance.
    """
    print(f"  Loading embedding model: {EMBEDDING_MODEL} (device={EMBEDDING_DEVICE})")

    model = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": EMBEDDING_DEVICE},
        encode_kwargs={
            "normalize_embeddings": True,   # cosine similarity friendly
            "batch_size": 64,               # tune down if RAM is tight
        },
    )

    print("  ✔ Embedding model ready.\n")
    return model
