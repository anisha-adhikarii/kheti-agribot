"""
api/app.py
──────────
FastAPI application factory.
Registers all routers and configures CORS.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes.ingest_route import router as ingest_router
from api.routes.chat_route import router as chat_router


def create_app() -> FastAPI:
    app = FastAPI(
        title="Agriculture RAG API",
        description="Upload PDFs and ask agriculture questions powered by Qdrant + Groq.",
        version="1.0.0",
    )

    # Allow all origins for development — restrict in production
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Routes ─────────────────────────────────────────────────────────────────
    app.include_router(ingest_router, tags=["Ingestion"])
    app.include_router(chat_router,   tags=["Chat"])

    @app.get("/", tags=["Health"])
    def health():
        return {"status": "ok", "message": "Agriculture RAG API is running."}

    return app
