import os
from dotenv import load_dotenv

load_dotenv()

# ── Paths ──────────────────────────────────────────────────────────────────────
PDF_DIR = "data/pdfs"

# ── Chunking ───────────────────────────────────────────────────────────────────
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

# ── Embeddings (HuggingFace) ───────────────────────────────────────────────────
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DEVICE = "cpu"          # change to "cuda" if GPU is available

# ── Qdrant ─────────────────────────────────────────────────────────────────────
QDRANT_URL     = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
QDRANT_COLLECTION = "agri_knowledge_base"
VECTOR_SIZE       = 384           # must match all-MiniLM-L6-v2 output dim

# ── Gemini ─────────────────────────────────────────────────────────────────────
# GEMINI_API_KEY    = os.getenv("GEMINI_API_KEY")
# GEMINI_MODEL      = "gemini-2.0-flash"

GROQ_API_KEY  = os.getenv("GROQ_API_KEY")
GROQ_MODEL    = "llama-3.3-70b-versatile"   # free + powerful

# ── Retrieval ──────────────────────────────────────────────────────────────────
TOP_K = 5                         # number of chunks to retrieve per query

