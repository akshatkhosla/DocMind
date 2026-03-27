"""
DocMind — Flask Application
============================
REST API + SSE streaming endpoint for the DocMind chat UI.

Endpoints:
  POST /api/upload          → ingest a document into ChromaDB
  GET  /api/documents       → list all ingested documents
  DELETE /api/documents/<id>→ remove a document
  POST /api/chat
            → run the agent (returns SSE stream)
  GET  /                    → serve the SPA
"""

import json
import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, Response, jsonify, request, send_from_directory, stream_with_context
from flask_cors import CORS
from werkzeug.utils import secure_filename

from agent import ingest_document, list_documents, delete_document, run_agent, serialize_history

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
BASE_DIR   = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
MAX_CONTENT_LENGTH = 20 * 1024 * 1024   # 20 MB

app = Flask(__name__, static_folder="static", template_folder="templates")
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
CORS(app)   # allow the dev frontend to call the API from any origin


def _allowed(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


# ---------------------------------------------------------------------------
# Document endpoints
# ---------------------------------------------------------------------------

@app.route("/api/upload", methods=["POST"])
def upload():
    """
    Accepts a multipart/form-data file upload.
    Saves the file, ingests it through the RAG pipeline, returns metadata.
    """
    if "file" not in request.files:
        return jsonify({"error": "No file part in request."}), 400

    file = request.files["file"]
    if not file.filename:
        return jsonify({"error": "No file selected."}), 400

    if not _allowed(file.filename):
        return jsonify({"error": f"Unsupported file type. Allowed: {ALLOWED_EXTENSIONS}"}), 400

    filename   = secure_filename(file.filename)
    saved_path = UPLOAD_DIR / filename
    file.save(str(saved_path))

    try:
        meta = ingest_document(str(saved_path), filename)
        return jsonify({"success": True, **meta})
    except Exception as exc:
        logger.exception("Ingestion failed for '%s'", filename)
        return jsonify({"error": str(exc)}), 500


@app.route("/api/documents", methods=["GET"])
def get_documents():
    """Return list of all ingested documents."""
    return jsonify(list_documents())


@app.route("/api/documents/<doc_id>", methods=["DELETE"])
def remove_document(doc_id: str):
    """Delete all chunks for a document."""
    remaining = delete_document(doc_id)
    return jsonify({"success": True, "remaining_chunks": remaining})


# ---------------------------------------------------------------------------
# Chat endpoint — Server-Sent Events (SSE) streaming
# ---------------------------------------------------------------------------

@app.route("/api/chat", methods=["POST"])
def chat():
    """
    Run the agentic RAG loop and stream the response via SSE.

    WHY SSE?
    The agent may take several seconds (tool calls + LLM calls).
    Server-Sent Events let us push tokens/events to the browser
    incrementally so the user sees progress immediately.

    Request JSON:
      { "message": "...", "history": [ {"role": "user/assistant", "content": "..."} ] }

    SSE events emitted:
      data: {"type": "token", "content": "..."}   ← text token
      data: {"type": "tool_call", "tool": "...", "input": {...}}
      data: {"type": "done"}
      data: {"type": "error", "content": "..."}
    """
    body    = request.get_json(force=True)
    message = body.get("message", "").strip()
    history = serialize_history(body.get("history", []))

    if not message:
        return jsonify({"error": "Empty message."}), 400

    api_key = os.getenv("ANTHROPIC_API_KEY", "")
    if not api_key:
        return jsonify({"error": "ANTHROPIC_API_KEY not set on server."}), 500

    def generate():
        try:
            for chunk in run_agent(message, history, api_key):
                # Tool event — already JSON-encoded by agent
                if chunk.startswith("<<EVENT>>"):
                    event_json = chunk[len("<<EVENT>>"):].strip()
                    yield f"data: {event_json}\n\n"
                else:
                    # Plain text token
                    payload = json.dumps({"type": "token", "content": chunk})
                    yield f"data: {payload}\n\n"

            yield f'data: {json.dumps({"type": "done"})}\n\n'

        except Exception as exc:
            logger.exception("Agent error")
            payload = json.dumps({"type": "error", "content": str(exc)})
            yield f"data: {payload}\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control":   "no-cache",
            "X-Accel-Buffering": "no",   # disable Nginx buffering if proxied
        },
    )


# ---------------------------------------------------------------------------
# Serve frontend
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return send_from_directory("templates", "index.html")


@app.route("/static/<path:path>")
def static_files(path):
    return send_from_directory("static", path)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("\n🧠 DocMind starting…")
    print("   Make sure ANTHROPIC_API_KEY is set in .env or your environment.\n")
    app.run(debug=True, port=5002, threaded=True)
