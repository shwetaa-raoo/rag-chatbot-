# Document-Based AI Assistant (Local RAG Chatbot)

A Retrieval-Augmented Generation (RAG) chatbot that answers questions about
uploaded PDF documents, with source citations — running **entirely locally**
using Ollama. No API keys, no cloud calls, no cost.

## Stack
- **LangChain** — orchestration
- **Ollama** — runs the LLM (`llama3.1:8b`) and embedding model (`nomic-embed-text`) locally
- **FAISS** — local vector similarity search
- **Streamlit** — web UI
- **PyPDF** — PDF text extraction

## Setup

1. Make sure Ollama is installed and the models are pulled:
   ```bash
   ollama pull llama3.1:8b
   ollama pull nomic-embed-text
   ```

2. Create a virtual environment and install dependencies:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

3. Run the app:
   ```bash
   streamlit run app.py
   ```

4. Open the URL Streamlit prints (usually `http://localhost:8501`), upload a
   PDF in the sidebar, and start asking questions.

## How it works

1. **Ingestion** (`ingest.py`): The PDF is loaded page-by-page, split into
   overlapping ~1000-character chunks, embedded into vectors using
   `nomic-embed-text`, and stored in a FAISS index.

2. **Retrieval + generation** (`rag_chain.py`): When you ask a question, the
   question itself is embedded and compared against all stored chunks to
   find the most semantically similar ones. Those chunks are passed to
   `llama3.1:8b` as context, which generates an answer grounded in that
   context — and the original chunks are returned alongside the answer so
   the UI can show citations (with page numbers).

3. **UI** (`app.py`): Streamlit handles file upload, chat history, and
   rendering citations in collapsible "Sources" sections under each answer.

## Notes / things to extend for a stronger CV bullet

- Add an eval script that measures retrieval quality (e.g., does the top
  retrieved chunk actually contain the answer?) on a small test set of Q&A pairs.
- Try hybrid search (keyword + semantic) instead of pure vector similarity.
- Add query rewriting (have the LLM reformulate vague questions before retrieval).
- Swap FAISS for ChromaDB to compare persistence/performance tradeoffs.
