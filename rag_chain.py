"""
rag_chain.py
------------
The "retrieval + generation" half of RAG.

Given a vector store and a user question:
1. Retrieve the most relevant chunks (semantic similarity search)
2. Feed those chunks + the question to a local LLM (via Ollama)
3. Return an answer along with the source chunks used, so the UI
   can display citations (page numbers, source snippets).
"""

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

LLM_MODEL = "llama3.1:8b"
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
    """Create a connection to the local Ollama LLM."""
    return ChatOllama(model=LLM_MODEL, temperature=0)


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
