# RAG Conversational Assistant

A production-ready question-answering system that lets you chat with your own documents. Built with LangChain, Ollama, ChromaDB, and FastAPI, runs fully locally with no API keys, no credits required.

---

## What it does

Drop any PDF or text file into a folder, call one endpoint to ingest it, and ask questions in natural language. The system finds the most relevant passages from your documents, feeds them to a local LLM, and returns a grounded answer with exact source citations, including page numbers.

You can ingest a single document or an entire collection. The system handles both. When multiple documents are loaded, retrieval works across all of them simultaneously and citations tell you exactly which file and page each answer came from.

No hallucinations from general knowledge. If the answer isn't in your documents, it says so.

---

## Demo

**Document:** Iran — Wikipedia (PDF, 70+ pages)  
**Chunks stored after ingestion:** 483

**Ingestion response:**
```json
{
  "chunks_stored": 483,
  "message": "Successfully stored 483 chunks."
}
```

**Question:**
```
What is the other name for Iran?
```

**Response:**
```json
{
  "answer": "According to the sources, the other name for Iran is \"Persia\". This name has historically been used in international contexts, though not by Iranian-speaking peoples themselves.",
  "citations": [
    { "source": "data/docs/Iran - Wikipedia.pdf", "page": 31 },
    { "source": "data/docs/Iran - Wikipedia.pdf", "page": 35 },
    { "source": "data/docs/Iran - Wikipedia.pdf", "page": 69 }
  ],
  "chunks_used": 4
}
```

Out of 483 stored chunks, the system retrieved the 4 most semantically relevant ones, synthesized them into a single answer, and cited the exact pages.

---

## Architecture

```
PDF / TXT files (one or many)
      │
      ▼
 Document Loader (PyPDF / TextLoader)
      │
      ▼
 Text Splitter (chunk size: 800, overlap: 100)
      │
      ▼
 Embeddings (Ollama · nomic-embed-text)
      │
      ▼
 Vector Store (ChromaDB — persisted to disk)
      │
      ▼
 Semantic Retrieval (top-k similarity search across all documents)
      │
      ▼
 LLM with context injection (Ollama · llama3.2)
      │
      ▼
 FastAPI response with citations (source file + page number)
```

---

## Stack

| Layer | Technology |
|---|---|
| API | FastAPI |
| LLM | Ollama (llama3.2) |
| Embeddings | Ollama (nomic-embed-text) |
| Vector store | ChromaDB |
| Orchestration | LangChain |
| Document parsing | PyPDF, TextLoader |

Runs entirely locally, no OpenAI account, no API costs, no data leaves your machine.

---

## Setup

### 1. Install Ollama

Download from [ollama.com](https://ollama.com) and pull the required models:

```bash
ollama pull nomic-embed-text
ollama pull llama3.2
```

### 2. Clone and install

```bash
git clone https://github.com/your-username/rag-assistant.git
cd rag-assistant-ollama
python -m venv venv
source venv/bin/activate  # Linux
pip install -r requirements.txt
```

### 3. Configure environment

```bash
cp .env.example .env
```

Default `.env` , no changes needed unless you want a different model.
```
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2
CHROMA_DB_PATH=./data/chroma_db
DOCS_PATH=./data/docs
```

### 4. Add your documents

You can add a single file or multiple files, both work the same way:

```bash
mkdir -p data/docs # If not exists

# Single document
cp your_file.pdf data/docs/

# Or multiple documents at once
cp report.pdf summary.txt notes.pdf data/docs/
```

Supported formats: `.pdf` and `.txt`.

### 5. Run

```bash
# Terminal 1 — keep Ollama running
ollama serve

# Terminal 2 — start the API
uvicorn app.main:app --reload
```

Open `http://localhost:8000/docs` for the interactive API UI.

---

## API Endpoints

### `POST /ingest`
Loads all documents from the docs folder into the vector store. Safe to call again after adding new files.

```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{}'
```

```json
{
  "chunks_stored": 483,
  "message": "Successfully stored 483 chunks."
}
```

### `POST /ask`
Ask a question. Returns an LLM-generated answer with citations.

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the other name for Iran?", "k": 4}'
```

The `k` parameter controls how many chunks are retrieved (default: 4, max: 10). Increase it for complex questions that may need more context.

### `POST /retrieve`
Raw semantic search — returns chunks without LLM generation. Useful for debugging retrieval quality.

```bash
curl -X POST http://localhost:8000/retrieve \
  -H "Content-Type: application/json" \
  -d '{"query": "Persian empire history", "k": 3}'
```

### `GET /health`
Check that the API is running.

---

## Working with multiple documents

All files in `data/docs/` are ingested into the same vector store. Retrieval automatically searches across all of them.

```
data/docs/
├── Iran - Wikipedia.pdf       → 483 chunks
├── History of Persia.pdf      → 210 chunks  
└── Middle East Overview.txt   →  95 chunks
                                 ──────────
                                 788 chunks total, all searchable
```

When the answer comes from multiple documents, each citation identifies its own source file and page:

```json
"citations": [
  { "source": "data/docs/Iran - Wikipedia.pdf", "page": 31 },
  { "source": "data/docs/History of Persia.pdf", "page": 12 }
]
```

---

## Project structure

```
rag_assistant/
├── app/
│   ├── main.py      # FastAPI endpoints and request/response schemas
│   ├── rag.py       # Document ingestion, chunking, embedding, retrieval
│   └── chain.py     # LLM chain, context injection, citation extraction
├── data/
│   ├── docs/        # Drop your PDF/TXT files here
│   └── chroma_db/   # Vector store (auto-created on first ingest)
├── .env.example
├── requirements.txt
└── README.md
```

---

## Design decisions

**Why ChromaDB?** It persists to disk out of the box, requires no external server, and handles hundreds of thousands of chunks comfortably. For larger scale, this layer can be swapped for Pinecone or Weaviate without changing the rest of the code.

**Why chunk size 800 with 100 overlap?** Small enough to retrieve precise passages, large enough to preserve sentence context across chunk boundaries. The overlap prevents answers from being cut off mid-thought. A single Wikipedia PDF produced 483 chunks at this setting — a good balance between granularity and context.

**Why Ollama instead of OpenAI?** Full local execution — no API costs, no data leaves your machine, works offline. The trade-off is slower inference. To switch to OpenAI, replace `ChatOllama` with `ChatOpenAI` in `chain.py` and add `OPENAI_API_KEY` to `.env`.

**Why a separate `/retrieve` endpoint?** Retrieval quality is the most common failure point in RAG systems. Having a dedicated debug endpoint makes it easy to inspect exactly what the system finds before the LLM processes it.

---

## License

MIT