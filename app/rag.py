"""
RAG pipeline: ingestion, embedding, retrieval.
"""
import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings

load_dotenv()

CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "./data/chroma_db")
DOCS_PATH = os.getenv("DOCS_PATH", "./data/docs")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")


def get_vectorstore() -> Chroma:
    """Return (or create) the Chroma vectorstore."""
    embeddings = OllamaEmbeddings(
        model="nomic-embed-text",
        base_url=OLLAMA_BASE_URL,
    )
    return Chroma(
        persist_directory=CHROMA_DB_PATH,
        embedding_function=embeddings,
        collection_name="documents",
    )


def ingest_documents(docs_path: Optional[str] = None) -> int:
    """
    Load all PDF and TXT files from docs_path,
    chunk them, embed, and store in Chroma.
    Returns the number of chunks stored.
    """
    path = Path(docs_path or DOCS_PATH)
    if not path.exists():
        raise FileNotFoundError(f"Documents folder not found: {path}")

    # Load files
    docs = []
    for file in path.iterdir():
        if file.suffix == ".pdf":
            loader = PyPDFLoader(str(file))
        elif file.suffix == ".txt":
            loader = TextLoader(str(file), encoding="utf-8")
        else:
            continue
        docs.extend(loader.load())

    if not docs:
        raise ValueError("No PDF or TXT files found in the documents folder.")

    # Chunk
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", ".", " "],
    )
    chunks = splitter.split_documents(docs)

    # Embed and store
    vectorstore = get_vectorstore()
    vectorstore.add_documents(chunks)

    return len(chunks)


def retrieve(query: str, k: int = 4) -> list[dict]:
    """
    Semantic search: return the top-k most relevant chunks
    with their source and page metadata.
    """
    vectorstore = get_vectorstore()
    results = vectorstore.similarity_search_with_score(query, k=k)

    return [
        {
            "content": doc.page_content,
            "source": doc.metadata.get("source", "unknown"),
            "page": doc.metadata.get("page", None),
            "score": round(float(score), 4),
        }
        for doc, score in results
    ]
