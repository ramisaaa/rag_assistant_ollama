"""
LLM chain: inject retrieved context, generate answer, track citations.
"""
import os
from langchain_community.chat_models import ChatOllama
from langchain.prompts import ChatPromptTemplate
from langchain.schema import StrOutputParser
from dotenv import load_dotenv

from app.rag import retrieve

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

SYSTEM_PROMPT = """You are a helpful assistant that answers questions based strictly on the provided context.

Rules:
- Only use information from the context below.
- If the answer is not in the context, say "I don't have enough information to answer this."
- At the end of your answer, list the sources you used as [Source: filename, page X].

Context:
{context}
"""

def build_context_block(chunks: list[dict]) -> str:
    """Format retrieved chunks into a single context string."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        source_label = chunk["source"]
        if chunk["page"] is not None:
            source_label += f", page {chunk['page']}"
        parts.append(f"[{i}] {chunk['content']}\n(Source: {source_label})")
    return "\n\n---\n\n".join(parts)


def extract_citations(chunks: list[dict]) -> list[dict]:
    """Return deduplicated list of sources used."""
    seen = set()
    citations = []
    for chunk in chunks:
        key = (chunk["source"], chunk.get("page"))
        if key not in seen:
            seen.add(key)
            citations.append({"source": chunk["source"], "page": chunk.get("page")})
    return citations


def answer(question: str, k: int = 4) -> dict:
    """
    Full RAG chain:
    1. Retrieve relevant chunks
    2. Build context block
    3. Call LLM
    4. Return answer + citations
    """
    chunks = retrieve(question, k=k)

    if not chunks:
        return {
            "answer": "No relevant documents found for your question.",
            "citations": [],
            "chunks_used": 0,
        }

    context = build_context_block(chunks)
    citations = extract_citations(chunks)

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ])

    llm = ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL, temperature=0)
    chain = prompt | llm | StrOutputParser()

    response = chain.invoke({"context": context, "question": question})

    return {
        "answer": response,
        "citations": citations,
        "chunks_used": len(chunks),
    }
