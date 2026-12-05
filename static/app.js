"use strict";

const STAGES = ["planning", "searching", "gathering", "analyzing", "synthesizing", "completed"];

const state = {
  currentSessionId: null,
  currentSession: null,
  eventSource: null,
  selectedDocIds: new Set(),
  docTextCache: new Map(),
  serverless: false,
  executionMode: "background",
  lastRequestPayload: null,
};

const el = {
  capabilityPills: document.getElementById("capabilityPills"),
  researchForm: document.getElementById("researchForm"),
  questionInput: document.getElementById("questionInput"),
  depthSelect: document.getElementById("depthSelect"),
  providerSelect: document.getElementById("providerSelect"),
  useWebSearch: document.getElementById("useWebSearch"),
  domainsInput: document.getElementById("domainsInput"),
  runBtn: document.getElementById("runBtn"),
  resetBtn: document.getElementById("resetBtn"),
  formError: document.getElementById("formError"),

  fileInput: document.getElementById("fileInput"),
  uploadBtn: document.getElementById("uploadBtn"),
  uploadError: document.getElementById("uploadError"),
  documentsList: document.getElementById("documentsList"),
  docCountBadge: document.getElementById("docCountBadge"),

  historyList: document.getElementById("historyList"),
  refreshHistoryBtn: document.getElementById("refreshHistoryBtn"),

  statusBadge: document.getElementById("statusBadge"),
  sessionMeta: document.getElementById("sessionMeta"),
  progressFill: document.getElementById("progressFill"),
  stagePipeline: document.getElementById("stagePipeline"),
  sessionError: document.getElementById("sessionError"),
  sessionErrorText: document.getElementById("sessionErrorText"),
  retryBtn: document.getElementById("retryBtn"),
  stepLog: document.getElementById("stepLog"),
  stepCount: document.getElementById("stepCount"),

  planCard: document.getElementById("planCard"),
  planObjective: document.getElementById("planObjective"),
  planSubQuestions: document.getElementById("planSubQuestions"),
  planQueries: document.getElementById("planQueries"),

  reportToolbar: document.getElementById("reportToolbar"),
  copyReportBtn: document.getElementById("copyReportBtn"),
  exportReportLink: document.getElementById("exportReportLink"),
  reportContent: document.getElementById("reportContent"),
  insightsContent: document.getElementById("insightsContent"),
  sourcesContent: document.getElementById("sourcesContent"),
  sourcesCount: document.getElementById("sourcesCount"),

  followupThread: document.getElementById("followupThread"),
  followupCount: document.getElementById("followupCount"),
  followupForm: document.getElementById("followupForm"),
  followupInput: document.getElementById("followupInput"),
  followupBtn: document.getElementById("followupBtn"),
  followupError: document.getElementById("followupError"),
};

function showError(node, message) {
  if (!message) {
    node.textContent = "";
    node.classList.add("hidden");
  } else {
    node.textContent = message;
    node.classList.remove("hidden");
  }
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function isSafeHttpUrl(url) {
  try {
    const u = new URL(url);
    return u.protocol === "http:" || u.protocol === "https:";
  } catch {
    return false;
  }
}

// XSS-safe inline text renderer supporting **bold**, `code`, [link](https://...), and [1] citations
function appendFormattedInline(parent, text) {
  const tokenRegex = /(\*\*[^*]+\*\*|`[^`]+`|\[[^\]]+\]\([^)]+\)|\[\d+\])/g;
  let lastIndex = 0;
  let match;

  while ((match = tokenRegex.exec(text)) !== null) {
    if (match.index > lastIndex) {
      parent.appendChild(document.createTextNode(text.slice(lastIndex, match.index)));
    }
    const token = match[0];
    if (token.startsWith("**") && token.endsWith("**")) {
      const strong = document.createElement("strong");
      strong.textContent = token.slice(2, -2);
      parent.appendChild(strong);
    } else if (token.startsWith("`") && token.endsWith("`")) {
      const code = document.createElement("code");
      code.textContent = token.slice(1, -1);
      parent.appendChild(code);
    } else if (/^\[\d+\]$/.test(token)) {
      const cid = token.slice(1, -1);
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "cite-link";
      btn.textContent = token;
      btn.addEventListener("click", () => focusCitation(cid));
      parent.appendChild(btn);
    } else {
      const linkMatch = token.match(/^\[([^\]]+)\]\(([^)]+)\)$/);
      if (linkMatch && isSafeHttpUrl(linkMatch[2])) {
        const a = document.createElement("a");
        a.href = linkMatch[2];
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        a.textContent = linkMatch[1];
        parent.appendChild(a);
      } else {
        parent.appendChild(document.createTextNode(token));
      }
    }
    lastIndex = tokenRegex.lastIndex;
  }

  if (lastIndex < text.length) {
    parent.appendChild(document.createTextNode(text.slice(lastIndex)));
  }
}

function renderSafeMarkdown(container, markdownText) {
  container.innerHTML = "";
  if (!markdownText) {
    const p = document.createElement("p");
    p.className = "empty-state";
    p.textContent = "No report generated yet.";
    container.appendChild(p);
    return;
  }

  const lines = markdownText.replace(/\r\n?/g, "\n").split("\n");
  let listEl = null;
  let listOrdered = false;

  const flushList = () => {
    if (listEl) {
      container.appendChild(listEl);
      listEl = null;
    }
  };

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) {
      flushList();
      continue;
    }

    const headingMatch = line.match(/^(#{1,3})\s+(.+)$/);
    if (headingMatch) {
      flushList();
      const level = headingMatch[1].length;
      const h = document.createElement(`h${level}`);
      appendFormattedInline(h, headingMatch[2]);
      container.appendChild(h);
      continue;
    }

    const ulMatch = line.match(/^[-*]\s+(.+)$/);
    if (ulMatch) {
      if (!listEl || listOrdered) {
        flushList();
        listEl = document.createElement("ul");
        listOrdered = false;
      }
      const li = document.createElement("li");
      appendFormattedInline(li, ulMatch[1]);
      listEl.appendChild(li);
      continue;
    }

    const olMatch = line.match(/^\d+\.\s+(.+)$/);
    if (olMatch) {
      if (!listEl || !listOrdered) {
        flushList();
        listEl = document.createElement("ol");
        listOrdered = true;
      }
      const li = document.createElement("li");
      appendFormattedInline(li, olMatch[1]);
      listEl.appendChild(li);
      continue;
    }

    flushList();
    const p = document.createElement("p");
    appendFormattedInline(p, line);
    container.appendChild(p);
  }
  flushList();
}

function switchTab(tabId) {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    const active = btn.dataset.tab === tabId;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === tabId);
  });
}

function focusCitation(cid) {
  switchTab("sourcesTab");
  const target = document.getElementById(`source-card-${cid}`);
  if (target) {
    target.scrollIntoView({ behavior: "smooth", block: "center" });
    target.style.borderColor = "var(--primary)";
    setTimeout(() => {
      target.style.borderColor = "";
    }, 1500);
  }
}

async function fetchConfig() {
  try {
    const res = await fetch("/api/config");
    const cfg = await res.json();
    state.serverless = Boolean(cfg.serverless);
    state.executionMode = cfg.execution_mode || "background";
    el.capabilityPills.innerHTML = "";

    const llmPill = document.createElement("span");
    const hasLlm = cfg.providers && cfg.providers.length > 0;
    llmPill.className = `pill ${hasLlm ? "pill-ok" : "pill-warn"}`;
    llmPill.textContent = hasLlm ? `LLM: ${cfg.providers.join(", ")}` : "LLM: Not configured";
    el.capabilityPills.appendChild(llmPill);

    const searchPill = document.createElement("span");
    searchPill.className = `pill ${cfg.search_configured ? "pill-ok" : "pill-warn"}`;
    searchPill.textContent = cfg.search_configured ? "Web Search: Tavily Ready" : "Web Search: Unconfigured";
    el.capabilityPills.appendChild(searchPill);

    if (cfg.serverless) {
      const modePill = document.createElement("span");
      modePill.className = "pill pill-warn";
      modePill.textContent = "Serverless Inline Mode (Ephemeral)";
      el.capabilityPills.appendChild(modePill);
    }
  } catch {
    el.capabilityPills.innerHTML = '<span class="pill pill-warn">Backend unreachable</span>';
  }
}

async function loadDocuments() {
  const res = await fetch("/api/documents");
  const docs = await res.json();
  el.docCountBadge.textContent = String(docs.length);
  el.documentsList.innerHTML = "";

  if (!docs.length) {
    const li = document.createElement("li");
    li.className = "empty-state";
    li.textContent = "No documents uploaded yet.";
    el.documentsList.appendChild(li);
    return;
  }

  for (const doc of docs) {
    const li = document.createElement("li");
    li.className = "item-row";

    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = state.selectedDocIds.has(doc.doc_id);
    cb.title = "Include in research";
    cb.addEventListener("change", () => {
      if (cb.checked) state.selectedDocIds.add(doc.doc_id);
      else state.selectedDocIds.delete(doc.doc_id);
    });

    const main = document.createElement("div");
    main.className = "item-main";
    const title = document.createElement("div");
    title.className = "item-title";
    title.textContent = doc.filename;
    const sub = document.createElement("div");
    sub.className = "item-sub";
    sub.textContent = `${doc.file_type} • ${formatBytes(doc.size_bytes)} • ${doc.chunk_count} chunks`;
    main.append(title, sub);

    const del = document.createElement("button");
    del.type = "button";
    del.className = "btn btn-ghost btn-sm";
    del.textContent = "×";
    del.title = "Delete document";
    del.addEventListener("click", async () => {
      await fetch(`/api/documents/${encodeURIComponent(doc.doc_id)}`, { method: "DELETE" });
      state.selectedDocIds.delete(doc.doc_id);
      loadDocuments();
    });

    li.append(cb, main, del);
    el.documentsList.appendChild(li);
  }
}

async function loadHistory() {
  const res = await fetch("/api/research");
  const sessions = await res.json();
  el.historyList.innerHTML = "";

  if (!sessions.length) {
    const li = document.createElement("li");
    li.className = "empty-state";
    li.textContent = "No past sessions yet.";
    el.historyList.appendChild(li);
    return;
  }

  for (const s of sessions) {
    const li = document.createElement("li");
    li.className = "item-row";

    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "history-btn";
    btn.addEventListener("click", () => loadSession(s.session_id));

    const title = document.createElement("div");
    title.className = "item-title";
    title.textContent = s.question.length > 68 ? `${s.question.slice(0, 68)}...` : s.question;

    const sub = document.createElement("div");
    sub.className = "item-sub";
    sub.textContent = `${s.status.toUpperCase()} • ${s.depth} • ${s.provider_used || "pending"}`;

    btn.append(title, sub);

    const del = document.createElement("button");
    del.type = "button";
    del.className = "btn btn-ghost btn-sm";
    del.textContent = "×";
    del.title = "Delete session";
    del.addEventListener("click", async () => {
      await fetch(`/api/research/${encodeURIComponent(s.session_id)}`, { method: "DELETE" });
      if (state.currentSessionId === s.session_id) {
        state.currentSessionId = null;
        state.currentSession = null;
      }
      loadHistory();
    });

    li.append(btn, del);
    el.historyList.appendChild(li);
  }
}

function renderSession(session) {
  state.currentSession = session;
  state.currentSessionId = session.session_id;

  el.sessionMeta.textContent = `Session ${session.session_id.slice(0, 8)} • Depth: ${session.depth} • Provider: ${session.provider_used || "pending"}`;
  el.progressFill.style.width = `${session.progress_pct}%`;

  el.statusBadge.textContent = session.status;
  el.statusBadge.className = "status-badge";
  if (session.status === "completed") el.statusBadge.classList.add("status-completed");
  else if (session.status === "failed") el.statusBadge.classList.add("status-failed");
  else el.statusBadge.classList.add("status-running");

  const currentStageIdx = STAGES.indexOf(session.status);
  el.stagePipeline.querySelectorAll(".stage-step").forEach((node) => {
    const idx = STAGES.indexOf(node.dataset.stage);
    node.classList.remove("active", "done");
    if (session.status === "completed") {
      node.classList.add("done");
    } else if (idx >= 0 && currentStageIdx >= 0) {
      if (idx < currentStageIdx) node.classList.add("done");
      else if (idx === currentStageIdx) node.classList.add("active");
    }
  });

  if (session.error) {
    el.sessionErrorText.textContent = session.error;
    el.sessionError.classList.remove("hidden");
  } else {
    el.sessionError.classList.add("hidden");
  }

  el.stepCount.textContent = String((session.steps || []).length);
  el.stepLog.innerHTML = "";
  for (const st of session.steps || []) {
    const li = document.createElement("li");
    li.textContent = `[${st.stage}] ${st.message}`;
    el.stepLog.appendChild(li);
  }

  // Plan
  if (session.plan) {
    el.planCard.classList.remove("hidden");
    el.planObjective.textContent = session.plan.objective;
    el.planSubQuestions.innerHTML = "";
    el.planQueries.innerHTML = "";
    for (const sq of session.plan.sub_questions || []) {
      const li = document.createElement("li");
      li.textContent = sq;
      el.planSubQuestions.appendChild(li);
    }
    for (const q of session.plan.search_queries || []) {
      const li = document.createElement("li");
      li.textContent = q;
      el.planQueries.appendChild(li);
    }
  } else {
    el.planCard.classList.add("hidden");
  }

  // Report
  if (session.report_markdown) {
    el.reportToolbar.classList.remove("hidden");
    if (state.serverless) {
      const blob = new Blob([session.report_markdown], { type: "text/markdown;charset=utf-8" });
      el.exportReportLink.href = URL.createObjectURL(blob);
      el.exportReportLink.download = `research_${session.session_id.slice(0, 8)}.md`;
    } else {
      el.exportReportLink.href = `/api/research/${encodeURIComponent(session.session_id)}/export`;
    }
    renderSafeMarkdown(el.reportContent, session.report_markdown);
  } else if (session.status !== "completed" && session.status !== "failed") {
    el.reportToolbar.classList.add("hidden");
    el.reportContent.innerHTML = '<p class="empty-state">Research in progress... report will render automatically once synthesis completes.</p>';
  }

  // Analysis & Gaps
  el.insightsContent.innerHTML = "";
  if (session.analysis) {
    const sections = [
      ["Verified Facts", session.analysis.facts],
      ["Interpretations", session.analysis.interpretations],
      ["Contradictions", session.analysis.contradictions],
      ["Knowledge Gaps", session.analysis.knowledge_gaps],
    ];
    for (const [label, items] of sections) {
      const box = document.createElement("div");
      box.className = "insight-box";
      const h3 = document.createElement("h3");
      h3.textContent = label;
      box.appendChild(h3);

      if (items && items.length) {
        const ul = document.createElement("ul");
        ul.className = "compact-list";
        for (const item of items) {
          const li = document.createElement("li");
          appendFormattedInline(li, item);
          ul.appendChild(li);
        }
        box.appendChild(ul);
      } else {
        const p = document.createElement("p");
        p.className = "helper-text";
        p.textContent = "None identified.";
        box.appendChild(p);
      }
      el.insightsContent.appendChild(box);
    }
    if (session.analysis.confidence_note) {
      const note = document.createElement("div");
      note.className = "insight-box";
      const h3 = document.createElement("h3");
      h3.textContent = "Confidence Assessment";
      const p = document.createElement("p");
      p.textContent = session.analysis.confidence_note;
      note.append(h3, p);
      el.insightsContent.appendChild(note);
    }
  } else {
    el.insightsContent.innerHTML = '<p class="empty-state">Analysis will appear once evidence is evaluated.</p>';
  }

  // Citations / Sources
  const sources = session.sources || [];
  el.sourcesCount.textContent = String(sources.length);
  el.sourcesContent.innerHTML = "";
  if (sources.length) {
    for (const src of sources) {
      const card = document.createElement("div");
      card.className = "source-card";
      card.id = `source-card-${src.citation_id}`;

      const header = document.createElement("div");
      header.className = "source-card-header";
      const idSpan = document.createElement("span");
      idSpan.className = "source-id";
      idSpan.textContent = `[${src.citation_id}]`;

      const typeBadge = document.createElement("span");
      typeBadge.className = "badge";
      typeBadge.textContent = src.source_type === "web" ? "Web" : "Document";

      const titleStrong = document.createElement("strong");
      titleStrong.textContent = src.title;
      header.append(idSpan, typeBadge, titleStrong);
      card.appendChild(header);

      if (src.url && isSafeHttpUrl(src.url)) {
        const a = document.createElement("a");
        a.className = "source-url";
        a.href = src.url;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        a.textContent = src.url;
        card.appendChild(a);
      } else {
        const originSpan = document.createElement("div");
        originSpan.className = "item-sub";
        originSpan.textContent = `Origin: ${src.origin}`;
        card.appendChild(originSpan);
      }

      const snippet = document.createElement("p");
      snippet.className = "source-snippet";
      snippet.textContent = src.snippet;
      card.appendChild(snippet);

      el.sourcesContent.appendChild(card);
    }
  } else {
    el.sourcesContent.innerHTML = '<p class="empty-state">No retrieved sources yet.</p>';
  }

  // Follow-ups
  const followups = session.followups || [];
  el.followupCount.textContent = String(followups.length);
  el.followupThread.innerHTML = "";
  const canFollowup = session.status === "completed" && sources.length > 0;
  el.followupInput.disabled = !canFollowup;
  el.followupBtn.disabled = !canFollowup;

  if (followups.length) {
    for (const fu of followups) {
      const turn = document.createElement("div");
      turn.className = "followup-turn";
      const q = document.createElement("div");
      q.className = "followup-q";
      q.textContent = `Q: ${fu.question}`;
      const ans = document.createElement("div");
      ans.className = "markdown-body";
      renderSafeMarkdown(ans, fu.answer_markdown);
      turn.append(q, ans);
      el.followupThread.appendChild(turn);
    }
  } else {
    const p = document.createElement("p");
    p.className = "empty-state";
    p.textContent = canFollowup
      ? "Ask a follow-up question below grounded in the gathered citations."
      : "Follow-up questions unlock once research completes with retrieved sources.";
    el.followupThread.appendChild(p);
  }

  const running = !["completed", "failed"].includes(session.status);
  el.runBtn.disabled = running;
}

function subscribeToSession(sessionId) {
  if (state.eventSource) {
    state.eventSource.close();
    state.eventSource = null;
  }

  const es = new EventSource(`/api/research/${encodeURIComponent(sessionId)}/stream`);
  state.eventSource = es;

  es.onmessage = (event) => {
    try {
      const data = JSON.parse(event.data);
      renderSession(data);
      if (data.status === "completed" || data.status === "failed") {
        es.close();
        state.eventSource = null;
        loadHistory();
      }
    } catch {
      // Ignore malformed chunk
    }
  };

  es.onerror = () => {
    es.close();
    state.eventSource = null;
    loadSession(sessionId);
  };
}

async function loadSession(sessionId) {
  const res = await fetch(`/api/research/${encodeURIComponent(sessionId)}`);
  if (!res.ok) return;
  const session = await res.json();
  renderSession(session);
  if (!["completed", "failed"].includes(session.status)) {
    subscribeToSession(sessionId);
  }
}

async function startResearch(payload) {
  showError(el.formError, "");
  state.lastRequestPayload = payload;
  el.runBtn.disabled = true;

  if (state.executionMode === "inline") {
    el.statusBadge.textContent = "running";
    el.statusBadge.className = "status-badge status-running";
    el.sessionMeta.textContent = "Running research pipeline inline...";
    el.progressFill.style.width = "30%";
  }

  try {
    const res = await fetch("/api/research", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) {
      el.runBtn.disabled = false;
      showError(el.formError, data.detail || "Failed to start research.");
      return;
    }
    renderSession(data);
    if (!["completed", "failed"].includes(data.status)) {
      subscribeToSession(data.session_id);
    }
    loadHistory();
  } catch (err) {
    el.runBtn.disabled = false;
    showError(el.formError, `Network error: ${err.message}`);
  }
}

// Event Listeners
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
});

el.researchForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const domains = el.domainsInput.value
    .split(",")
    .map((d) => d.trim())
    .filter(Boolean);

  const inlineDocs = [];
  if (state.serverless) {
    for (const id of state.selectedDocIds) {
      const cached = state.docTextCache.get(id);
      if (cached) inlineDocs.push(cached);
    }
  }

  startResearch({
    question: el.questionInput.value.trim(),
    depth: el.depthSelect.value,
    provider: el.providerSelect.value,
    use_web_search: el.useWebSearch.checked,
    document_ids: Array.from(state.selectedDocIds),
    inline_documents: inlineDocs,
    allowed_domains: domains,
  });
});

el.resetBtn.addEventListener("click", () => {
  el.questionInput.value = "";
  el.domainsInput.value = "";
  showError(el.formError, "");
});

el.retryBtn.addEventListener("click", () => {
  if (state.lastRequestPayload) {
    startResearch(state.lastRequestPayload);
  }
});

el.uploadBtn.addEventListener("click", async () => {
  showError(el.uploadError, "");
  const file = el.fileInput.files && el.fileInput.files[0];
  if (!file) {
    showError(el.uploadError, "Select a file first.");
    return;
  }

  const formData = new FormData();
  formData.append("file", file);
  el.uploadBtn.disabled = true;
  try {
    const res = await fetch("/api/documents", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) {
      showError(el.uploadError, data.detail || "Upload failed.");
    } else {
      state.selectedDocIds.add(data.doc_id);
      if (data.extracted_text) {
        state.docTextCache.set(data.doc_id, {
          doc_id: data.doc_id,
          filename: data.filename,
          text: data.extracted_text,
        });
      }
      el.fileInput.value = "";
      await loadDocuments();
    }
  } catch (err) {
    showError(el.uploadError, `Upload error: ${err.message}`);
  } finally {
    el.uploadBtn.disabled = false;
  }
});

el.refreshHistoryBtn.addEventListener("click", loadHistory);

el.copyReportBtn.addEventListener("click", async () => {
  if (!state.currentSession || !state.currentSession.report_markdown) return;
  await navigator.clipboard.writeText(state.currentSession.report_markdown);
  el.copyReportBtn.textContent = "Copied!";
  setTimeout(() => {
    el.copyReportBtn.textContent = "Copy Markdown";
  }, 1400);
});

el.followupForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  showError(el.followupError, "");
  if (!state.currentSessionId) return;

  const q = el.followupInput.value.trim();
  if (!q) return;

  el.followupBtn.disabled = true;
  el.followupInput.disabled = true;
  try {
    const body = { question: q, provider: el.providerSelect.value };
    if (state.serverless && state.currentSession) {
      body.session_context = state.currentSession;
    }
    const res = await fetch(
      `/api/research/${encodeURIComponent(state.currentSessionId)}/followup`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      }
    );
    const data = await res.json();
    if (!res.ok) {
      showError(el.followupError, data.detail || "Follow-up failed.");
    } else {
      el.followupInput.value = "";
      if (state.serverless && state.currentSession) {
        state.currentSession.followups = [...(state.currentSession.followups || []), data];
        renderSession(state.currentSession);
      } else {
        await loadSession(state.currentSessionId);
      }
    }
  } catch (err) {
    showError(el.followupError, `Error: ${err.message}`);
  } finally {
    el.followupBtn.disabled = false;
    el.followupInput.disabled = false;
  }
});

// Initialize
fetchConfig();
loadDocuments();
loadHistory();
