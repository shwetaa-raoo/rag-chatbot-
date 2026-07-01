"""
app.py
------
Streamlit UI: upload a PDF, ask questions about it, see answers with
citations back to the source pages.

Run with: streamlit run app.py
"""

import os
import tempfile
import streamlit as st

from ingest import ingest_pdf
from rag_chain import answer_question

st.set_page_config(page_title="Document AI Assistant", page_icon="📄")
st.title("📄 Document-Based AI Assistant")
st.caption("Runs fully locally with Ollama — no API keys, no cloud calls.")

# --- Session state setup ---
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of (question, answer, sources)
if "current_file" not in st.session_state:
    st.session_state.current_file = None

# --- Sidebar: upload + status ---
with st.sidebar:
    st.header("Upload a document")
    uploaded_file = st.file_uploader("Choose a PDF", type=["pdf"])

    if uploaded_file is not None and uploaded_file.name != st.session_state.current_file:
        with st.spinner("Reading and indexing document... this can take a minute on CPU."):
            # Save the uploaded file to a temp path so PyPDFLoader can read it
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name

            vector_store, chunks = ingest_pdf(tmp_path)
            st.session_state.vector_store = vector_store
            st.session_state.current_file = uploaded_file.name
            st.session_state.chat_history = []  # reset chat for new document

            os.unlink(tmp_path)  # clean up temp file

        st.success(f"Indexed {len(chunks)} chunks from {uploaded_file.name}")

    if st.session_state.current_file:
        st.info(f"Active document: **{st.session_state.current_file}**")

# --- Main area: chat interface ---
if st.session_state.vector_store is None:
    st.info("Upload a PDF in the sidebar to get started.")
else:
    # Replay chat history
    for question, answer, sources in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            st.write(answer)
            with st.expander("Sources"):
                for i, src in enumerate(sources, start=1):
                    page = src.metadata.get("page", "?")
                    st.markdown(f"**Source {i} (page {page}):**")
                    st.text(src.page_content[:300] + "...")

    # New question input
    question = st.chat_input("Ask a question about your document...")
    if question:
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = answer_question(st.session_state.vector_store, question)

            st.write(result["answer"])
            with st.expander("Sources"):
                for i, src in enumerate(result["sources"], start=1):
                    page = src.metadata.get("page", "?")
                    st.markdown(f"**Source {i} (page {page}):**")
                    st.text(src.page_content[:300] + "...")

        st.session_state.chat_history.append(
            (question, result["answer"], result["sources"])
        )
