"""
server.py
─────────
Starts the FastAPI server with Uvicorn.

Usage:
    python server.py
"""

import uvicorn
from api.app import create_app

app = create_app()

if __name__ == "__main__":
    uvicorn.run(
        "server:app",
        host="0.0.0.0",
        port=8000,
        reload=True,       # auto-restart on code changes
    )
