"""
ingest.py
---------
Takes a PDF file, splits it into chunks, embeds those chunks using a local
Ollama embedding model, and stores the result in a FAISS vector index.

Uses PyMuPDF (fitz) for extraction — it handles a much wider range of PDF
types than PyPDFLoader, including PDFs exported from Word, Google Docs, etc.
"""

import os
import re
import fitz  # PyMuPDF
from langchain.schema import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

EMBEDDING_MODEL = "nomic-embed-text"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def fix_letter_spaced_text(text: str) -> str:
    """Fix PDFs that render each letter as its own text element."""
    segments = re.split(r"(\s{2,})", text)
    fixed_segments = []
    for segment in segments:
        if segment.isspace() or not segment.strip():
            fixed_segments.append(segment)
            continue
        tokens = segment.split(" ")
        single_char_ratio = sum(1 for t in tokens if len(t) == 1) / max(len(tokens), 1)
        if single_char_ratio > 0.5:
            fixed_segments.append("".join(tokens))
        else:
            fixed_segments.append(segment)
    return "".join(fixed_segments)


def load_and_split_pdf(pdf_path: str):
    """Load a PDF with PyMuPDF and split into overlapping text chunks."""
    doc = fitz.open(pdf_path)

    pages = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text()
        text = fix_letter_spaced_text(text)
        if text.strip():  # skip image-only pages silently
            pages.append(Document(
                page_content=text,
                metadata={"source": os.path.basename(pdf_path), "page": page_num}
            ))

    doc.close()

    if not pages:
        raise ValueError(
            "No text could be extracted from this PDF — it appears to be "
            "fully image-based or scanned. For scanned documents, OCR would "
            "be needed (e.g. pytesseract)."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(pages)
    chunks = [c for c in chunks if c.page_content.strip()]

    if not chunks:
        raise ValueError("PDF loaded but produced no usable text chunks.")

    return chunks


def build_vector_store(chunks, persist_path: str = None):
    """Embed chunks locally via Ollama and store them in a FAISS index."""
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

    # Pre-check: confirm Ollama is reachable before hitting FAISS
    test = embeddings.embed_documents([chunks[0].page_content])
    if not test:
        raise ValueError(
            "Ollama returned no embeddings — make sure it is running: ollama serve"
        )

    vector_store = FAISS.from_documents(chunks, embeddings)

    if persist_path:
        vector_store.save_local(persist_path)

    return vector_store


def load_vector_store(persist_path: str):
    """Reload a previously saved FAISS index from disk."""
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    return FAISS.load_local(
        persist_path,
        embeddings,
        allow_dangerous_deserialization=True,
    )


def ingest_pdf(pdf_path: str, persist_path: str = None):
    """Convenience wrapper: load -> split -> embed -> store, in one call."""
    chunks = load_and_split_pdf(pdf_path)
    vector_store = build_vector_store(chunks, persist_path)
    return vector_store, chunks


if __name__ == "__main__":
    sample_path = os.path.join("data", "sample.pdf")
    if os.path.exists(sample_path):
        vs, chunks = ingest_pdf(sample_path, persist_path="data/faiss_index")
        print(f"Ingested {len(chunks)} chunks from {sample_path}")
    else:
        print(f"No file found at {sample_path} — drop a PDF there to test.")