"""
RAG Pipeline — DocMind
======================
This module handles the full Retrieval-Augmented Generation pipeline:

  1. INGESTION  → parse docs → chunk text → embed → store in ChromaDB
  2. RETRIEVAL  → embed query → similarity search → return top-k chunks

Key concepts:
  - Chunking: We split documents into overlapping windows so context
    isn't lost at chunk boundaries.
  - Embeddings: SentenceTransformers maps text → dense vectors (floats).
    Similar meaning = similar vectors = small cosine distance.
  - ChromaDB: A local vector DB that indexes those embeddings and lets
    us do fast approximate nearest-neighbour (ANN) search.
"""

import os
import uuid
import logging
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CHUNK_SIZE    = 512   # target tokens per chunk (we approximate with chars)
CHUNK_OVERLAP = 64    # overlap between adjacent chunks to preserve context
CHARS_PER_TOK = 4     # rough estimate: 1 token ≈ 4 characters
CHUNK_CHARS   = CHUNK_SIZE * CHARS_PER_TOK          # ≈ 2048 chars
OVERLAP_CHARS = CHUNK_OVERLAP * CHARS_PER_TOK       # ≈ 256 chars
TOP_K         = 5     # number of chunks to retrieve per query

EMBED_MODEL   = "all-MiniLM-L6-v2"   # fast, 384-dim, great quality/speed tradeoff
COLLECTION    = "docmind_chunks"


# ---------------------------------------------------------------------------
# Singleton helpers  (lazy-load so startup is fast)
# ---------------------------------------------------------------------------
_embedder: Optional[SentenceTransformer] = None
_chroma_client = None
_collection = None


def _get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        logger.info("Loading embedding model '%s'…", EMBED_MODEL)
        # Temporarily disable proxy environment variables to avoid incompatibility
        # with older SentenceTransformers versions that don't accept 'proxies' kwarg
        proxy_vars = {}
        for var in ['HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy', 'ALL_PROXY', 'all_proxy']:
            if var in os.environ:
                proxy_vars[var] = os.environ.pop(var)
        
        try:
            _embedder = SentenceTransformer(EMBED_MODEL)
        finally:
            # Restore proxy variables for other operations
            os.environ.update(proxy_vars)
    return _embedder


def _get_collection():
    global _chroma_client, _collection
    if _collection is None:
        db_path = Path(__file__).parent.parent / "chroma_db"
        db_path.mkdir(exist_ok=True)
        _chroma_client = chromadb.PersistentClient(
            path=str(db_path),
            settings=Settings(anonymized_telemetry=False),
        )
        _collection = _chroma_client.get_or_create_collection(
            name=COLLECTION,
            metadata={"hnsw:space": "cosine"},   # cosine similarity
        )
        logger.info("ChromaDB collection '%s' ready (%d docs).",
                    COLLECTION, _collection.count())
    return _collection


# ---------------------------------------------------------------------------
# Text extraction helpers
# ---------------------------------------------------------------------------

def _extract_text(file_path: str) -> str:
    """Extract raw text from PDF, DOCX, or plain-text files."""
    ext = Path(file_path).suffix.lower()

    if ext == ".pdf":
        import PyPDF2
        text_parts = []
        with open(file_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                text_parts.append(page.extract_text() or "")
        return "\n".join(text_parts)

    elif ext in (".docx", ".doc"):
        from docx import Document
        doc = Document(file_path)
        return "\n".join(p.text for p in doc.paragraphs)

    else:  # treat as plain text / markdown / code
        with open(file_path, "r", errors="replace") as f:
            return f.read()


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def _chunk_text(text: str, doc_id: str, filename: str) -> list[dict]:
    """
    Split `text` into overlapping character windows.

    Returns a list of chunk dicts:
      { "id": str, "text": str, "doc_id": str, "filename": str, "chunk_index": int }

    WHY OVERLAP?
    If a sentence spans the boundary between chunk N and chunk N+1,
    without overlap the LLM would only see half of it in each chunk.
    Overlap means both chunks include that sentence, so the retriever
    can surface it completely.
    """
    chunks = []
    start = 0
    idx = 0

    while start < len(text):
        end = start + CHUNK_CHARS
        chunk_text = text[start:end].strip()

        if chunk_text:
            chunks.append({
                "id":          f"{doc_id}_chunk_{idx}",
                "text":        chunk_text,
                "doc_id":      doc_id,
                "filename":    filename,
                "chunk_index": idx,
            })
            idx += 1

        # Move forward by (CHUNK_CHARS - OVERLAP_CHARS) so the next chunk
        # re-uses the last OVERLAP_CHARS characters of this chunk.
        start += CHUNK_CHARS - OVERLAP_CHARS

    return chunks


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def ingest_document(file_path: str, filename: str) -> dict:
    """
    Full ingestion pipeline for one document:
      extract → chunk → embed → upsert into ChromaDB

    Returns metadata about what was ingested.
    """
    doc_id = str(uuid.uuid4())
    logger.info("Ingesting '%s' (doc_id=%s)…", filename, doc_id)

    # 1. Extract
    text = _extract_text(file_path)
    if not text.strip():
        raise ValueError(f"Could not extract text from '{filename}'.")

    # 2. Chunk
    chunks = _chunk_text(text, doc_id, filename)
    logger.info("  → %d chunks created.", len(chunks))

    # 3. Embed  (batch for speed — SentenceTransformers handles batching internally)
    embedder   = _get_embedder()
    texts      = [c["text"] for c in chunks]
    embeddings = embedder.encode(texts, show_progress_bar=False).tolist()
    # embeddings shape: (num_chunks, 384)

    # 4. Upsert into ChromaDB
    collection = _get_collection()
    collection.upsert(
        ids        = [c["id"] for c in chunks],
        embeddings = embeddings,
        documents  = texts,
        metadatas  = [
            {"doc_id": c["doc_id"], "filename": c["filename"], "chunk_index": c["chunk_index"]}
            for c in chunks
        ],
    )
    logger.info("  → Upserted into ChromaDB. Total docs: %d.", collection.count())

    return {
        "doc_id":       doc_id,
        "filename":     filename,
        "num_chunks":   len(chunks),
        "total_chars":  len(text),
    }


def retrieve_chunks(query: str, top_k: int = TOP_K, doc_filter: Optional[str] = None) -> list[dict]:
    """
    Retrieve the most relevant chunks for a query.

    Steps:
      1. Embed the query with the same model used at ingestion time.
      2. Ask ChromaDB for the top_k nearest vectors (cosine similarity).
      3. Return chunks with their text and relevance scores.

    Args:
        query:      The user's question or search string.
        top_k:      How many chunks to return.
        doc_filter: Optional doc_id — restrict search to one document.
    """
    embedder  = _get_embedder()
    q_vec     = embedder.encode([query]).tolist()   # shape: (1, 384)

    collection = _get_collection()

    where = {"doc_id": doc_filter} if doc_filter else None

    results = collection.query(
        query_embeddings = q_vec,
        n_results        = top_k,
        where            = where,
        include          = ["documents", "metadatas", "distances"],
    )

    # Unpack ChromaDB's nested lists (it supports batch queries, so results
    # are always wrapped in an outer list — we only sent 1 query).
    chunks = []
    for text, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        chunks.append({
            "text":        text,
            "filename":    meta.get("filename", "unknown"),
            "doc_id":      meta.get("doc_id", ""),
            "chunk_index": meta.get("chunk_index", 0),
            # ChromaDB returns cosine *distance* (0=identical, 2=opposite).
            # Convert to similarity score 0–1 for readability.
            "score":       round(1 - dist / 2, 4),
        })

    return chunks


def list_documents() -> list[dict]:
    """Return a deduplicated list of all ingested documents."""
    collection = _get_collection()
    if collection.count() == 0:
        return []

    results = collection.get(include=["metadatas"])
    seen, docs = set(), []
    for meta in results["metadatas"]:
        doc_id = meta.get("doc_id")
        if doc_id and doc_id not in seen:
            seen.add(doc_id)
            docs.append({"doc_id": doc_id, "filename": meta.get("filename", "?")})
    return docs


def delete_document(doc_id: str) -> int:
    """Delete all chunks belonging to a document. Returns number deleted."""
    collection = _get_collection()
    collection.delete(where={"doc_id": doc_id})
    return collection.count()
