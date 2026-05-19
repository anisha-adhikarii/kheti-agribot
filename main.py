"""
main.py
───────
CLI entry point for the Agriculture RAG Chatbot.

Usage:
    python main.py --ingest          # ingest only
    python main.py --chat            # chat only (if already ingested)
    python main.py --ingest --chat   # ingest then chat (use this for in-memory)
"""

import argparse
import sys


def main():
    parser = argparse.ArgumentParser(
        description="Agriculture RAG Chatbot",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--ingest", action="store_true", help="Load PDFs and store in Qdrant")
    parser.add_argument("--chat",   action="store_true", help="Start the terminal chatbot")

    args = parser.parse_args()

    if not args.ingest and not args.chat:
        parser.print_help()
        sys.exit(1)

    if args.ingest:
        from src.ingest import run_ingestion
        run_ingestion()

    if args.chat:
        from src.chat import run_chat
        run_chat()


if __name__ == "__main__":
    main()