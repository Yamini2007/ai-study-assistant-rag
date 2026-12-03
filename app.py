"""
app.py — Streamlit Web Interface for the RAG Document Q&A Assistant.

Features:
- Upload one or more PDF files from the sidebar and index them into ChromaDB.
- Ask questions in a chat interface with conversation memory.
- Toggle between Strict Mode (document-only answers + fallback) and Explain Mode.
- View top-4 retrieved source chunks, file names, page numbers, and similarity
  scores inside a "Sources" expander under each answer.
"""

from pathlib import Path
import streamlit as st

from generator import generate_answer
from ingest import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    clear_database,
    get_embedding_model,
    ingest_pdf,
    list_indexed_files,
)
from retriever import DEFAULT_TOP_K, retrieve_chunks

DATA_DIR = Path("./data")
DATA_DIR.mkdir(parents=True, exist_ok=True)


@st.cache_resource(show_spinner="Loading embedding model (all-MiniLM-L6-v2)...")
def load_cached_embedding_model():
    """Cache the embedding model across Streamlit reruns for fast responses."""
    return get_embedding_model()


def render_sources_expander(sources: list[dict]) -> None:
    """Display retrieved chunks, citations, and similarity scores in an expander."""
    with st.expander(f"Sources ({len(sources)} retrieved chunks)"):
        if not sources:
            st.info("No matching document chunks were retrieved for this question.")
            return

        for idx, src in enumerate(sources, start=1):
            st.markdown(
                f"**{idx}. `{src['file_name']}` — Page {src['page']}** "
                f"(Similarity: `{src['similarity']:.4f}`)"
            )
            st.caption(src["text"])
            if idx < len(sources):
                st.divider()


def main() -> None:
    """Render the Streamlit RAG Document Q&A Assistant app."""
    st.set_page_config(
        page_title="RAG Document Q&A Assistant",
        page_icon="📚",
        layout="wide",
    )

    st.title("📚 RAG Document Q&A Assistant")
    st.caption(
        "Upload PDFs, ask questions, and get answers grounded in your documents "
        "with page-level citations powered by ChromaDB + Gemini 3.5 Flash Lite."    )

    # Pre-load the local sentence-transformer model once at startup.
    load_cached_embedding_model()

    # Initialize conversation memory in Streamlit's session_state.
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # -----------------------------------------------------------------------
    # Sidebar: PDF Upload, Knowledge Base Status, and Mode Toggle
    # -----------------------------------------------------------------------
    with st.sidebar:
        st.header("1. Upload PDFs")
        uploaded_files = st.file_uploader(
            "Choose one or more PDF files",
            type=["pdf"],
            accept_multiple_files=True,
        )

        if st.button("Process & Index PDFs", type="primary", use_container_width=True):
            if not uploaded_files:
                st.warning("Please upload at least one PDF file first.")
            else:
                total_chunks = 0
                with st.spinner("Extracting text, chunking, and embedding..."):
                    for uploaded_file in uploaded_files:
                        # Save uploaded bytes into ./data/ so PyMuPDF can read it.
                        save_path = DATA_DIR / uploaded_file.name
                        save_path.write_bytes(uploaded_file.getbuffer())

                        chunks_added = ingest_pdf(
                            str(save_path),
                            chunk_size=DEFAULT_CHUNK_SIZE,
                            chunk_overlap=DEFAULT_CHUNK_OVERLAP,
                        )
                        total_chunks += chunks_added

                st.success(
                    f"Indexed {len(uploaded_files)} PDF(s) into {total_chunks} chunks!"
                )

        st.divider()
        st.header("2. Indexed Documents")
        indexed_files = list_indexed_files()
        if indexed_files:
            for fname in indexed_files:
                st.write(f"- `{fname}`")
        else:
            st.info("No PDFs indexed yet. Upload a PDF above to get started.")

        if st.button("Clear Knowledge Base", use_container_width=True):
            clear_database()
            st.session_state.messages = []
            st.success("Cleared ChromaDB vectors and chat history.")
            st.rerun()

        st.divider()
        st.header("3. Answer Settings")

        # Strict / Explain toggle
        strict_mode = st.toggle(
            "Strict Mode (Document-only)",
            value=True,
            help=(
                "ON = Strict Mode: answers only from PDFs and says "
                "'I don't know based on the documents.' if not found. "
                "OFF = Explain Mode: cites PDFs and adds beginner-friendly explanations."
            ),
        )
        mode = "strict" if strict_mode else "explain"
        st.caption(
            f"Current mode: **{'Strict' if strict_mode else 'Explain'}**"
        )

        top_k = st.slider(
            "Top-K chunks to retrieve",
            min_value=1,
            max_value=8,
            value=DEFAULT_TOP_K,
            help="Number of most similar chunks sent to Gemini as context.",
        )

        if st.button("Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # -----------------------------------------------------------------------
    # Main Chat Area: Render Conversation History & Accept New Questions
    # -----------------------------------------------------------------------
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and "sources" in message:
                render_sources_expander(message["sources"])

    user_query = st.chat_input("Ask a question about your uploaded PDFs...")
    if user_query:
        if not list_indexed_files():
            st.warning("Please upload and index at least one PDF in the sidebar first.")
            return

        # 1. Show the user's message immediately.
        with st.chat_message("user"):
            st.markdown(user_query)

        # Snapshot prior messages before appending the new turn so chat history
        # passed to Gemini does not duplicate the current question.
        prior_history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages
        ]
        st.session_state.messages.append({"role": "user", "content": user_query})

        # 2. Retrieve top-k chunks + generate Gemini answer.
        with st.chat_message("assistant"):
            with st.spinner("Searching documents and generating answer..."):
                chunks = retrieve_chunks(user_query, top_k=top_k)
                try:
                    answer = generate_answer(
                        query=user_query,
                        chunks=chunks,
                        chat_history=prior_history,
                        mode=mode,
                    )
                except ValueError as config_err:
                    st.error(str(config_err))
                    return
                except Exception as api_err:
                    st.error(f"Gemini API error: {api_err}")
                    return

            st.markdown(answer)
            render_sources_expander(chunks)

        # 3. Save assistant response and its retrieved sources in memory.
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "sources": chunks,
            }
        )


if __name__ == "__main__":
    main()
