"""
streamlit_app.py
────────────────
Streamlit UI for the Agriculture RAG Chatbot.
Calls FastAPI backend running on http://localhost:8000

Run:
    streamlit run streamlit_app.py
"""

import requests
import uvicorn
import streamlit as st

API_BASE = "http://localhost:8000"

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🌾 Agriculture RAG Chatbot",
    page_icon="🌾",
    layout="wide",
)

st.title("🌾 Agriculture RAG Chatbot")
st.caption("Upload a PDF, configure chunking, then ask questions.")

# ── Sidebar — Upload & Ingest ──────────────────────────────────────────────────
with st.sidebar:
    st.header("📄 Upload & Ingest PDF")

    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])

    st.subheader("⚙️ Chunk Settings")
    chunk_size    = st.slider("Chunk Size",    min_value=100, max_value=4000, value=1000, step=50)
    chunk_overlap = st.slider("Chunk Overlap", min_value=0,   max_value=1000, value=150,  step=10)

    ingest_btn = st.button("🚀 Ingest PDF", use_container_width=True, type="primary")

    if ingest_btn:
        if uploaded_file is None:
            st.warning("Please upload a PDF first.")
        else:
            with st.spinner("Ingesting PDF... this may take a moment."):
                try:
                    response = requests.post(
                        f"{API_BASE}/ingest",
                        files={"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")},
                        data={"chunk_size": chunk_size, "chunk_overlap": chunk_overlap},
                        timeout=300,
                    )
                    if response.status_code == 200:
                        data = response.json()
                        st.success(f"✅ {data['message']}")
                        st.info(
                            f"📊 Pages: {data['total_pages']} | "
                            f"Chunks: {data['total_chunks']} | "
                            f"Time: {data['elapsed_sec']}s"
                        )
                        st.session_state["ingested"] = True
                    else:
                        st.error(f"❌ Error: {response.json().get('detail', 'Unknown error')}")
                except requests.exceptions.ConnectionError:
                    st.error("❌ Cannot connect to API. Is `python server.py` running?")

    # Status indicator
    if st.session_state.get("ingested"):
        st.success("✅ PDF ready — ask questions!")
    else:
        st.warning("⚠️ No PDF ingested yet.")

# ── Main — Chat ────────────────────────────────────────────────────────────────

# Init chat history
if "messages" not in st.session_state:
    st.session_state["messages"] = []

# Display chat history
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            st.caption(f"📚 Sources: {', '.join(msg['sources'])}")

# Chat input
question = st.chat_input("Ask an agriculture question...")

if question:
    if not st.session_state.get("ingested"):
        st.warning("⚠️ Please upload and ingest a PDF first using the sidebar.")
    else:
        # Show user message
        st.session_state["messages"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        # Get answer from API
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = requests.post(
                        f"{API_BASE}/chat",
                        json={"question": question},
                        timeout=60,
                    )
                    if response.status_code == 200:
                        data = response.json()
                        answer  = data["answer"]
                        sources = data.get("sources", [])

                        st.markdown(answer)
                        if sources:
                            st.caption(f"📚 Sources: {', '.join(sources)}")

                        st.session_state["messages"].append({
                            "role": "assistant",
                            "content": answer,
                            "sources": sources,
                        })
                    else:
                        err = response.json().get("detail", "Unknown error")
                        st.error(f"❌ {err}")

                except requests.exceptions.ConnectionError:
                    st.error("❌ Cannot connect to API. Is `python server.py` running?")

# Clear chat button
if st.session_state.get("messages"):
    if st.button("🗑️ Clear Chat"):
        st.session_state["messages"] = []
        st.rerun()