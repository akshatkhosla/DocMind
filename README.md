# DocMind — Document Q&A with RAG + LLM Agents

DocMind is a local-first document intelligence web app for teams and individuals who want to get fast, fact-backed answers from their own files. It combines:

- Document ingestion (PDF/DOCX/TXT) and chunked embedding
- A local ChromaDB vector store for persistent semantic search
- A scaffolded RAG agent that can use tool calls and chain reasoning with LLM support
- A streaming chat frontend (SSE) for interactive answer construction

It currently supports Google Gemini / Anthropic Claude-style tool usage via the `agent/` layer and is built with Flask (Python) + vanilla JS frontend.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                        FRONTEND (HTML/JS)                        │
│  • Upload UI → POST /api/upload                                  │
│  • Chat UI   → POST /api/chat (consumes SSE stream)              │
└───────────────────────────┬──────────────────────────────────────┘
                            │ HTTP / SSE
┌───────────────────────────▼──────────────────────────────────────┐
│                      FLASK BACKEND (app.py)                      │
│  /api/upload  →  ingest_document()                               │
│  /api/chat    →  run_agent()  →  SSE stream                      │
└────────────┬──────────────────────────────┬──────────────────────┘
             │                              │
┌────────────▼──────────────┐   ┌───────────▼───────────────────────┐
│      RAG PIPELINE         │   │        AGENT LOOP                 │
│   agent/rag.py            │   │     agent/agent.py                │
│                           │   │                                   │
│  ingest_document()        │   │  1. Send msg + history to Claude  │
│   ├─ extract text         │   │  2. If tool_use block:            │
│   ├─ chunk with overlap   │   │     → execute_tool()              │
│   ├─ embed (MiniLM)       │   │     → send tool_result back       │
│   └─ upsert ChromaDB      │   │  3. Repeat until end_turn         │
│                           │   │  4. Stream final text via SSE     │
│  retrieve_chunks()        │   │                                   │
│   ├─ embed query          │   │  Tools available to Claude:       │
│   └─ cosine ANN search    │   │   • search_documents              │
│                           │   │   • list_documents                │
└────────────┬──────────────┘   │   • summarise_document            │
             │                  └───────────────────────────────────┘
┌────────────▼──────────────┐
│   ChromaDB (local)        │
│   chroma_db/              │
│   • Persistent storage    │
│   • HNSW index (cosine)   │
│   • 384-dim embeddings    │
└───────────────────────────┘
```

---

## Setup

### 1. Clone & create virtualenv

```bash
git clone <repo>
cd docmind
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> First run downloads the `all-MiniLM-L6-v2` model (~90MB). Subsequent runs use the cache.

### 3. Set your API key

```bash
cp .env.example .env
# Edit .env and paste your Anthropic API key
```

### 4. Run

```bash
python app.py
# Open http://localhost:5000
```

## Demo video
https://github.com/user-attachments/assets/7152a8dc-e7cb-4b19-b93d-f4f9dbbd5b02

---

## Deep-dive: How RAG Works

### Ingestion pipeline

```
Raw file (PDF/DOCX/TXT)
        │
        ▼
  Text extraction          ← PyPDF2 / python-docx / plain read
        │
        ▼
  Chunking (overlap)       ← 512-token windows, 64-token overlap
        │                     Overlap preserves context at boundaries
        ▼
  Embedding                ← all-MiniLM-L6-v2 → 384-dim float vector
        │                     "Similar meaning = similar vector"
        ▼
  ChromaDB upsert          ← stores vector + text + metadata
```

### Retrieval pipeline

```
User query
        │
        ▼
  Embed query              ← same model as ingestion (critical!)
        │
        ▼
  Cosine ANN search        ← ChromaDB HNSW index
        │                     Returns top-k nearest vectors
        ▼
  Chunks + scores          ← returned to agent as tool result
        │
        ▼
  Claude synthesises       ← grounds answer in retrieved text
```

### Why cosine similarity?
Cosine similarity measures the angle between two vectors, ignoring magnitude.
A short sentence and a long paragraph about the same topic will have similar
cosine similarity even though their magnitudes differ. This makes it robust
for semantic search across chunks of varying length.

---

## Deep-dive: How Agent Tool Use Works

### The agentic loop

```python
while True:
    response = claude.messages.create(tools=TOOLS, messages=messages)

    if response.stop_reason == "end_turn":
        return response.text          # done!

    if response.stop_reason == "tool_use":
        for tool_block in response.content:
            result = execute_tool(tool_block.name, tool_block.input)
            messages.append(tool_result(result))
        # loop → Claude sees results and continues
```

### Tool schema anatomy

```python
{
    "name": "search_documents",
    "description": "...",   # ← Claude reads this to decide WHEN to call
    "input_schema": {       # ← JSON Schema for args; Claude fills these in
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "..."},
            "top_k": {"type": "integer", "default": 5},
        },
        "required": ["query"],
    }
}
```

The description is essentially a prompt that tells the model when and how to
use the tool. Treat it with the same care as a system prompt.

### Multi-step reasoning example

```
User: "Compare the revenue figures in Q1 and Q2 reports"

Iteration 1:
  Claude → tool_use: list_documents()
  Result: ["Q1_report.pdf", "Q2_report.pdf"]

Iteration 2:
  Claude → tool_use: search_documents(query="Q1 revenue figures", doc_id=...)
  Result: [chunk with Q1 numbers]

Iteration 3:
  Claude → tool_use: search_documents(query="Q2 revenue figures", doc_id=...)
  Result: [chunk with Q2 numbers]

Iteration 4:
  Claude → end_turn: "Q1 revenue was $X vs Q2 $Y, a Z% increase..."
```

---

## Project Structure

```
docmind/
├── app.py                  # Flask app, REST API, SSE endpoint
├── requirements.txt
├── .env.example
├── agent/
│   ├── __init__.py
│   ├── rag.py              # RAG pipeline: ingest + retrieve
│   ├── tools.py            # Tool schemas + execution
│   └── agent.py            # Agentic loop
├── templates/
│   └── index.html          # Single-page app
├── static/
│   ├── css/style.css
│   └── js/app.js           # SSE consumer, upload, chat UI
├── uploads/                # Saved uploaded files
└── chroma_db/              # Persistent ChromaDB data
```

---

## Extending DocMind

Ideas to explore next:

- **Hybrid search**: Combine BM25 (keyword) + vector search, merge with RRF
- **Re-ranking**: Use a cross-encoder to re-score retrieved chunks for better precision
- **Multi-modal**: Add image extraction from PDFs using `pdfplumber`
- **Streaming embeddings**: True token-by-token streaming with `client.messages.stream()`
- **Conversation memory**: Summarise long histories before sending to the API
- **Evaluation**: Add RAGAS metrics (faithfulness, context recall, answer relevancy)
