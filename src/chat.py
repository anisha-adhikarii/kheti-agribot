"""
src/chat.py
───────────
Terminal chatbot — reads user questions, runs the RAG chain, prints answers.

Usage (via main.py):
    python main.py --chat
"""

from src.chain import build_rag_chain

BANNER = """
╔══════════════════════════════════════════════╗
║       🌾  Agriculture RAG Chatbot  🌾        ║  ║
║         Type  'exit' or 'quit' to stop             ║
╚══════════════════════════════════════════════╝
"""


def run_chat() -> None:
    """Start the interactive terminal chat loop."""
    print(BANNER)
    print("Initialising — loading models and connecting to Qdrant …\n")

    chain = build_rag_chain()
    print("✅ Ready!  Ask me anything about agriculture.\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nGoodbye! 👋")
            break

        if not question:
            continue

        if question.lower() in {"exit", "quit", "bye"}:
            print("Goodbye! 👋")
            break

        print("\nAssistant: ", end="", flush=True)

        try:
            answer = chain.invoke(question)
            print(answer)
        except Exception as e:
            print(f"[Error] {e}")

        print()   # blank line between turns
