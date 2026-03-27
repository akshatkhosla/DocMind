"""
Agent Tools — DocMind
=====================
This module defines the *tools* that the Claude agent can call.

WHAT IS TOOL USE?
  The Anthropic API lets you pass a `tools` list to the model.
  Claude can then respond with a `tool_use` block instead of plain text,
  specifying which tool to call and with what arguments.  Your code
  executes the tool and sends the result back as a `tool_result` message.
  Claude then synthesises a final answer using that result.

  Think of it like function-calling:  Claude decides WHEN to call a tool
  and with WHAT args.  Python decides HOW to run it.

WHY THIS PATTERN?
  - The LLM is great at reasoning, but can't directly query a DB.
  - The DB is great at retrieval, but can't reason or generate prose.
  - Tools bridge the two: the LLM decides what to look up; Python looks it up.

Tools defined here:
  1. search_documents  — semantic search over ingested chunks (core RAG tool)
  2. list_documents    — list all uploaded documents by name
  3. summarise_document— retrieve many chunks from one doc and summarize
"""

from typing import Optional

from agent.rag import retrieve_chunks, list_documents, TOP_K

# ---------------------------------------------------------------------------
# Tool schemas  (Anthropic tool-use format)
# ---------------------------------------------------------------------------
# Each tool is a dict with:
#   name        → identifier Claude uses in tool_use blocks
#   description → natural-language explanation that helps Claude decide when
#                 to use this tool  (VERY important — treat like a prompt)
#   input_schema→ JSON Schema describing the expected arguments

TOOLS = [
    {
        "name": "search_documents",
        "description": (
            "Search the user's uploaded documents for information relevant to a query. "
            "Use this tool whenever the user asks a question that might be answered by "
            "their documents, or when you need specific facts, quotes, or details. "
            "Returns the most semantically similar text chunks with relevance scores."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "The search query. Phrase it as a question or keyword string "
                        "that captures what you're looking for. Be specific."
                    ),
                },
                "top_k": {
                    "type": "integer",
                    "description": f"Number of chunks to retrieve (default {TOP_K}, max 10).",
                    "default": TOP_K,
                },
                "doc_id": {
                    "type": "string",
                    "description": (
                        "Optional. Restrict search to a specific document by its doc_id. "
                        "Use list_documents to find doc_ids."
                    ),
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "list_documents",
        "description": (
            "List all documents the user has uploaded. Returns each document's "
            "filename and doc_id. Use this when the user asks what documents are "
            "available, or before searching within a specific document."
        ),
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    {
        "name": "summarise_document",
        "description": (
            "Retrieve a broad set of chunks from a specific document to produce a "
            "comprehensive summary.  Use this when the user asks to summarise or "
            "get an overview of an entire document."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "doc_id": {
                    "type": "string",
                    "description": "The doc_id of the document to summarise.",
                },
                "filename": {
                    "type": "string",
                    "description": "Human-readable name of the document (for context).",
                },
            },
            "required": ["doc_id"],
        },
    },
]


# ---------------------------------------------------------------------------
# Tool execution
# ---------------------------------------------------------------------------

def execute_tool(tool_name: str, tool_input: dict) -> str:
    """
    Dispatch a tool call from Claude and return a string result.

    This function is called by the agent loop whenever Claude emits a
    `tool_use` block.  The result is wrapped in a `tool_result` message
    and sent back to Claude so it can continue reasoning.
    """

    if tool_name == "search_documents":
        return _run_search(
            query  = tool_input["query"],
            top_k  = tool_input.get("top_k", TOP_K),
            doc_id = tool_input.get("doc_id"),
        )

    elif tool_name == "list_documents":
        docs = list_documents()
        if not docs:
            return "No documents have been uploaded yet."
        lines = [f"- {d['filename']}  (doc_id: {d['doc_id']})" for d in docs]
        return "Available documents:\n" + "\n".join(lines)

    elif tool_name == "summarise_document":
        doc_id   = tool_input["doc_id"]
        filename = tool_input.get("filename", doc_id)
        # Use a broad query to pull many representative chunks
        chunks = retrieve_chunks(
            query      = "summary overview main topics key points",
            top_k      = 10,
            doc_filter = doc_id,
        )
        if not chunks:
            return f"No content found for document '{filename}'."
        context = "\n\n---\n\n".join(c["text"] for c in chunks)
        return f"[Content from '{filename}' for summarisation]\n\n{context}"

    else:
        return f"Unknown tool: {tool_name}"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _run_search(query: str, top_k: int, doc_id: Optional[str]) -> str:
    """Run semantic search and format results for the LLM."""
    chunks = retrieve_chunks(query, top_k=min(top_k, 10), doc_filter=doc_id)

    if not chunks:
        return "No relevant content found in the uploaded documents."

    parts = []
    for i, chunk in enumerate(chunks, 1):
        parts.append(
            f"[Chunk {i} | {chunk['filename']} | score: {chunk['score']}]\n{chunk['text']}"
        )

    return "\n\n---\n\n".join(parts)
