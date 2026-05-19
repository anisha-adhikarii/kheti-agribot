"""
src/vector_store.py
───────────────────
In-memory Qdrant — no Docker, no server needed.
Data lives in RAM for the duration of the process.
"""

from typing import List

from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams
# from config import QDRANT_COLLECTION, QDRANT_URL, QDRANT_API_KEY, VECTOR_SIZE, TOP_K

from config import QDRANT_COLLECTION, VECTOR_SIZE, TOP_K
from src.embeddings import get_embedding_model

# Single shared in-memory client for the whole process
# _client = QdrantClient(":memory:")

QDRANT_URL     = "https://493875cb-c954-4d0e-ba97-65fb223650fa.eu-west-2-0.aws.cloud.qdrant.io"
QDRANT_API_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6ODAyNjUwOGYtZDUyNC00NWNlLTgyZjQtNDQxYjQ3OTRkNmQ3In0.2mwFgWVExM6GPcpKMzW7m_dqtqvPnSMkbPEpy6d6hFg"

_client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY,
    check_compatibility=False,
)

# Global vector store — shared between ingest and retriever
_vector_store: QdrantVectorStore = None


def ensure_collection() -> None:
    existing = {c.name for c in _client.get_collections().collections}
    if QDRANT_COLLECTION not in existing:
        _client.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )
        print(f"  ✔ Created collection: '{QDRANT_COLLECTION}'")
    else:
        print(f"  ✔ Collection ready: '{QDRANT_COLLECTION}'")


def upsert_documents(chunks: List[Document]) -> QdrantVectorStore:
    global _vector_store

    if not chunks:
        raise ValueError("No chunks provided to upsert.")

    embeddings = get_embedding_model()
    ensure_collection()

    print(f"  Upserting {len(chunks)} chunk(s) into in-memory Qdrant ...")

    # Add texts directly via the client — avoids from_documents creating a new client
    texts     = [c.page_content for c in chunks]
    metadatas = [c.metadata for c in chunks]
    vectors   = embeddings.embed_documents(texts)

    from qdrant_client.http.models import PointStruct
    points = [
        PointStruct(id=i, vector=vectors[i], payload={"page_content": texts[i], **metadatas[i]})
        for i in range(len(texts))
    ]
    _client.upsert(collection_name=QDRANT_COLLECTION, points=points)

    # Wrap in LangChain vector store for retrieval
    _vector_store = QdrantVectorStore(
        client=_client,
        collection_name=QDRANT_COLLECTION,
        embedding=embeddings,
    )

    print("  ✔ Upsert complete.\n")
    return _vector_store


def get_vector_store() -> QdrantVectorStore:
    global _vector_store
    if _vector_store is None:
        embeddings = get_embedding_model()
        _vector_store = QdrantVectorStore(
            client=_client,
            collection_name=QDRANT_COLLECTION,
            embedding=embeddings,
        )
    return _vector_store


def get_retriever():
    return get_vector_store().as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K},
    )