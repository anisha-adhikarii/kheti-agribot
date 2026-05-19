"""
src/llm.py
──────────
Initialises and returns the chat model via LangChain.
"""

# from functools import lru_cache
# from langchain_google_genai import ChatGoogleGenerativeAI
# from config import GEMINI_API_KEY, GEMINI_MODEL

from functools import lru_cache
from langchain_groq import ChatGroq
from config import GROQ_API_KEY, GROQ_MODEL


@lru_cache(maxsize=1)
def get_llm() -> ChatGroq:
    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY is not set in your .env file.")

    return ChatGroq(
        model=GROQ_MODEL,
        api_key=GROQ_API_KEY,
        temperature=0.3,
    )