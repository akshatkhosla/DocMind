/**
 * DocMind Frontend — app.js
 * Handles: document upload, document list, chat SSE streaming
 */

// ─── State ──────────────────────────────────────────────────────────────────
const state = {
  history: [],          // [{role, content}] — conversation history for the API
  documents: [],        // list of ingested documents from server
  isStreaming: false,   // prevent double-sends
};

// ─── DOM refs ────────────────────────────────────────────────────────────────
const $messages    = document.getElementById("messages");
const $input       = document.getElementById("messageInput");
const $sendBtn     = document.getElementById("sendBtn");
const $fileInput   = document.getElementById("fileInput");
const $uploadZone  = document.getElementById("uploadZone");
const $uploadStatus= document.getElementById("uploadStatus");
const $progressFill= document.getElementById("uploadProgressFill");
const $statusText  = document.getElementById("uploadStatusText");
const $docList     = document.getElementById("docList");
const $refreshDocs = document.getElementById("refreshDocs");
const $clearChat   = document.getElementById("clearChat");
const $toolToast   = document.getElementById("toolToast");
const $toolToastTxt= document.getElementById("toolToastText");
const $chatSubtitle= document.getElementById("chatSubtitle");

// ─── Init ────────────────────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  loadDocuments();
  setupUpload();
  setupInput();
  setupExampleButtons();
  $refreshDocs.addEventListener("click", loadDocuments);
  $clearChat.addEventListener("click", clearChat);
});

// ─── Document management ─────────────────────────────────────────────────────

async function loadDocuments() {
  try {
    const res  = await fetch("/api/documents");
    const docs = await res.json();
    state.documents = docs;
    renderDocList(docs);
    if (docs.length > 0) {
      $chatSubtitle.textContent = `${docs.length} document${docs.length > 1 ? "s" : ""} loaded`;
    } else {
      $chatSubtitle.textContent = "Upload a document to get started";
    }
  } catch (e) {
    console.error("Failed to load documents", e);
  }
}

function renderDocList(docs) {
  $docList.innerHTML = "";
  if (!docs.length) {
    $docList.innerHTML = '<li class="doc-empty">No documents yet</li>';
    return;
  }
  docs.forEach(doc => {
    const li = document.createElement("li");
    li.className = "doc-item";
    li.innerHTML = `
      <span class="doc-item-icon">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
          <path d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z"/>
        </svg>
      </span>
      <span class="doc-item-name" title="${doc.filename}">${doc.filename}</span>
      <button class="doc-delete" data-id="${doc.doc_id}" title="Remove document">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
          <path d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16"/>
        </svg>
      </button>
    `;
    li.querySelector(".doc-delete").addEventListener("click", (e) => {
      e.stopPropagation();
      deleteDocument(doc.doc_id, doc.filename);
    });
    $docList.appendChild(li);
  });
}

async function deleteDocument(docId, filename) {
  if (!confirm(`Remove "${filename}" from DocMind?`)) return;
  try {
    await fetch(`/api/documents/${docId}`, { method: "DELETE" });
    await loadDocuments();
  } catch (e) {
    console.error("Delete failed", e);
  }
}

// ─── File Upload ─────────────────────────────────────────────────────────────

function setupUpload() {
  // File input change
  $fileInput.addEventListener("change", () => {
    if ($fileInput.files[0]) uploadFile($fileInput.files[0]);
  });

  // Drag & drop
  $uploadZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    $uploadZone.classList.add("drag-over");
  });
  $uploadZone.addEventListener("dragleave", () => {
    $uploadZone.classList.remove("drag-over");
  });
  $uploadZone.addEventListener("drop", (e) => {
    e.preventDefault();
    $uploadZone.classList.remove("drag-over");
    const file = e.dataTransfer.files[0];
    if (file) uploadFile(file);
  });
}

async function uploadFile(file) {
  const allowedExts = [".pdf", ".docx", ".txt", ".md"];
  const ext = "." + file.name.split(".").pop().toLowerCase();
  if (!allowedExts.includes(ext)) {
    alert(`Unsupported file type '${ext}'. Please use PDF, DOCX, TXT, or MD.`);
    return;
  }

  // Show progress UI
  $uploadStatus.style.display = "block";
  $progressFill.style.width = "10%";
  $statusText.textContent = `Uploading ${file.name}…`;

  const formData = new FormData();
  formData.append("file", file);

  try {
    // Animate progress bar (fake — real progress needs XHR)
    const progressInterval = setInterval(() => {
      const current = parseFloat($progressFill.style.width);
      if (current < 80) $progressFill.style.width = (current + 8) + "%";
    }, 300);

    const res  = await fetch("/api/upload", { method: "POST", body: formData });
    const data = await res.json();

    clearInterval(progressInterval);

    if (!res.ok || data.error) {
      throw new Error(data.error || "Upload failed");
    }

    $progressFill.style.width = "100%";
    $statusText.textContent = `✓ ${data.filename} — ${data.num_chunks} chunks indexed`;

    setTimeout(() => {
      $uploadStatus.style.display = "none";
      $progressFill.style.width = "0%";
    }, 2500);

    await loadDocuments();

    // Add a system message to chat
    appendSystemMessage(`📄 "${data.filename}" ingested — ${data.num_chunks} chunks indexed in ChromaDB.`);

  } catch (err) {
    $statusText.textContent = `❌ ${err.message}`;
    $progressFill.style.width = "0%";
    setTimeout(() => { $uploadStatus.style.display = "none"; }, 3000);
  }

  $fileInput.value = "";
}

// ─── Chat ────────────────────────────────────────────────────────────────────

function setupInput() {
  $input.addEventListener("input", () => {
    $sendBtn.disabled = !$input.value.trim() || state.isStreaming;
    // Auto-resize textarea
    $input.style.height = "auto";
    $input.style.height = Math.min($input.scrollHeight, 160) + "px";
  });

  $input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (!$sendBtn.disabled) sendMessage();
    }
  });

  $sendBtn.addEventListener("click", sendMessage);
}

function setupExampleButtons() {
  document.querySelectorAll(".example-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      $input.value = btn.dataset.prompt;
      $sendBtn.disabled = false;
      sendMessage();
    });
  });
}

async function sendMessage() {
  const text = $input.value.trim();
  if (!text || state.isStreaming) return;

  // Clear welcome card if present
  const welcome = $messages.querySelector(".welcome-card");
  if (welcome) welcome.remove();

  // Render user message
  appendMessage("user", text);
  state.history.push({ role: "user", content: text });

  $input.value = "";
  $input.style.height = "auto";
  $sendBtn.disabled = true;
  state.isStreaming = true;

  // Typing indicator
  const typingEl = appendTypingIndicator();

  // Create assistant message container (fill as tokens arrive)
  let assistantEl = null;
  let assistantText = "";

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text, history: state.history.slice(0, -1) }),
    });

    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.error || "Server error");
    }

    // Parse Server-Sent Events
    const reader  = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop(); // keep incomplete line in buffer

      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;
        const jsonStr = line.slice(6).trim();
        if (!jsonStr) continue;

        let event;
        try { event = JSON.parse(jsonStr); } catch { continue; }

        if (event.type === "token") {
          // Remove typing indicator once first token arrives
          if (typingEl) typingEl.remove();
          if (!assistantEl) {
            assistantEl = appendMessage("assistant", "");
          }
          assistantText += event.content;
          renderMessageContent(assistantEl, assistantText);
          scrollToBottom();

        } else if (event.type === "tool_call") {
          // Show tool toast
          showToolToast(event.tool, event.input);
          // Show inline tool indicator in the message area
          appendToolIndicator(event.tool, event.input);

        } else if (event.type === "done") {
          hideToolToast();
          // Save final assistant text to history
          if (assistantText) {
            state.history.push({ role: "assistant", content: assistantText });
          }

        } else if (event.type === "error") {
          throw new Error(event.content);
        }
      }
    }

  } catch (err) {
    typingEl?.remove();
    hideToolToast();
    appendSystemMessage(`⚠️ Error: ${err.message}`);
    console.error(err);
  }

  hideToolToast();
  state.isStreaming = false;
  $sendBtn.disabled = !$input.value.trim();
}

// ─── Message rendering ────────────────────────────────────────────────────────

function appendMessage(role, text) {
  const wrap = document.createElement("div");
  wrap.className = `message ${role}`;

  const avatarSvg = role === "user"
    ? `<svg viewBox="0 0 24 24" fill="currentColor"><path d="M12 12c2.7 0 4.8-2.1 4.8-4.8S14.7 2.4 12 2.4 7.2 4.5 7.2 7.2 9.3 12 12 12zm0 2.4c-3.2 0-9.6 1.6-9.6 4.8v2.4h19.2v-2.4c0-3.2-6.4-4.8-9.6-4.8z"/></svg>`
    : `<svg viewBox="0 0 24 24" fill="currentColor"><path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm-1 14H9V8h2v8zm4 0h-2V8h2v8z"/></svg>`;

  wrap.innerHTML = `
    <div class="msg-avatar"><span class="msg-avatar-icon">${avatarSvg}</span></div>
    <div class="msg-body">
      <p class="msg-role">${role === "user" ? "You" : "DocMind"}</p>
      <div class="msg-content"></div>
    </div>
  `;

  renderMessageContent(wrap, text);
  $messages.appendChild(wrap);
  scrollToBottom();
  return wrap;
}

function renderMessageContent(wrap, text) {
  const content = wrap.querySelector(".msg-content");
  if (!content) return;
  // Very basic markdown: bold, code, headers
  let html = text
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/^### (.+)$/gm, "<h3>$1</h3>")
    .replace(/^## (.+)$/gm, "<h2>$1</h2>")
    .replace(/^# (.+)$/gm, "<h1>$1</h1>")
    .replace(/\n/g, "<br/>");
  content.innerHTML = html;
}

function appendTypingIndicator() {
  const wrap = document.createElement("div");
  wrap.className = "message assistant";
  wrap.innerHTML = `
    <div class="msg-avatar"><span class="msg-avatar-icon">
      <svg viewBox="0 0 24 24" fill="currentColor"><path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm-1 14H9V8h2v8zm4 0h-2V8h2v8z"/></svg>
    </span></div>
    <div class="msg-body">
      <p class="msg-role">DocMind</p>
      <div class="msg-content">
        <div class="typing-indicator"><span></span><span></span><span></span></div>
      </div>
    </div>
  `;
  $messages.appendChild(wrap);
  scrollToBottom();
  return wrap;
}

function appendToolIndicator(toolName, toolInput) {
  const el = document.createElement("div");
  el.className = "tool-indicator";
  const label = toolName === "search_documents"
    ? `⚡ search_documents("${toolInput.query || ""}")`
    : toolName === "list_documents"
    ? "⚡ list_documents()"
    : `⚡ ${toolName}(${JSON.stringify(toolInput)})`;
  el.innerHTML = `<span class="tool-dot"></span><span>${label}</span>`;
  $messages.appendChild(el);
  scrollToBottom();
}

function appendSystemMessage(text) {
  const el = document.createElement("div");
  el.className = "tool-indicator";
  el.style.margin = "0 auto";
  el.innerHTML = `<span>${text}</span>`;
  $messages.appendChild(el);
  scrollToBottom();
}

function clearChat() {
  state.history = [];
  $messages.innerHTML = "";
  // Re-add welcome card
  const card = document.createElement("div");
  card.className = "welcome-card";
  card.innerHTML = `
    <h2>Welcome to DocMind</h2>
    <p>Upload your documents in the sidebar, then ask anything about them.</p>
    <div class="example-prompts">
      <button class="example-btn" data-prompt="Summarise all my documents">Summarise all documents</button>
      <button class="example-btn" data-prompt="What are the key findings?">Key findings</button>
      <button class="example-btn" data-prompt="List the main topics covered">Main topics</button>
    </div>
  `;
  $messages.appendChild(card);
  setupExampleButtons();
}

// ─── Tool toast ───────────────────────────────────────────────────────────────

let toastTimeout;
function showToolToast(toolName, input) {
  clearTimeout(toastTimeout);
  const labels = {
    search_documents: `Searching: "${input.query || ""}"`,
    list_documents:   "Listing documents…",
    summarise_document: "Reading document…",
  };
  $toolToastTxt.textContent = labels[toolName] || `Calling ${toolName}…`;
  $toolToast.classList.add("visible");
}
function hideToolToast() {
  $toolToast.classList.remove("visible");
}

// ─── Helpers ──────────────────────────────────────────────────────────────────

function scrollToBottom() {
  $messages.scrollTop = $messages.scrollHeight;
}
