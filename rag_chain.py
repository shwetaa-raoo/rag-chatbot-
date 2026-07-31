"""
rag_chain.py
------------
The "retrieval + generation" half of RAG.
Given a vector store and a user question:
1. Retrieve the most relevant chunks (semantic similarity search)
2. Feed those chunks + the question to an LLM (via Groq's free API)
3. Return an answer along with the source chunks used, so the UI
   can display citations (page numbers, source snippets).
"""
import os
import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

LLM_MODEL = "llama-3.1-8b-instant"
NUM_CHUNKS_TO_RETRIEVE = 4
ANSWER_PROMPT = ChatPromptTemplate.from_template(
    """You are a helpful assistant answering questions using ONLY the
provided context. If the answer isn't in the context, say you don't
know — do not make things up.
Context:
{context}
Question: {question}
Answer clearly and concisely. After your answer, do not add anything else.
"""
)


def get_llm():
    """Create a connection to the Groq-hosted LLM."""
    api_key = st.secrets.get("GROQ_API_KEY") or os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is not set. Add it under your app's Settings > "
            "Secrets on Streamlit Cloud, or as an environment variable locally."
        )
    return ChatGroq(model=LLM_MODEL, temperature=0, api_key=api_key)


def retrieve_chunks(vector_store, question: str, k: int = NUM_CHUNKS_TO_RETRIEVE):
    """Find the k most relevant chunks for a given question."""
    return vector_store.similarity_search(question, k=k)


def format_context(chunks) -> str:
    """Join retrieved chunks into a single context block for the prompt."""
    return "\n\n---\n\n".join(chunk.page_content for chunk in chunks)


def answer_question(vector_store, question: str):
    """Full RAG pipeline: retrieve relevant chunks, then generate an answer.

    Returns a dict with the answer text and the source chunks used,
    so the caller (app.py) can show citations next to the answer.
    """
    chunks = retrieve_chunks(vector_store, question)
    context = format_context(chunks)
    llm = get_llm()
    prompt = ANSWER_PROMPT.format(context=context, question=question)
    response = llm.invoke(prompt)
    return {
        "answer": response.content,
        "sources": chunks,
    }
