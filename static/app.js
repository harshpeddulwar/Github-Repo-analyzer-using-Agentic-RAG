/**
 * GitHub Repo Analyzer - Frontend Client Logic
 * Connects Vanilla HTML/CSS/JS interface to FastAPI Backend
 */

// Determine API Base URL (works both when served from FastAPI or via file://)
const API_BASE = window.location.origin.startsWith("http") 
    ? window.location.origin 
    : "http://localhost:8000";

// Global App State
const state = {
    theme: localStorage.getItem("rag_theme") || "dark",
    currentMode: "ingest", // "ingest" | "qa"
    activeRepoName: null,
    activeRepoPath: null,
    repoVectors: 0,
    files: [],
    history: [],
    isProcessingQuery: false,
    isIngesting: false
};

// DOM Elements
const elements = {
    root: document.documentElement,
    sidebar: document.getElementById("sidebar"),
    btnCollapseSidebar: document.getElementById("btn-collapse-sidebar"),
    btnOpenSidebar: document.getElementById("btn-open-sidebar"),
    btnNewChat: document.getElementById("btn-new-chat"),
    btnThemeToggle: document.getElementById("btn-theme-toggle"),
    themeText: document.getElementById("theme-text"),
    
    // Sidebar Repo Info
    sidebarRepoName: document.getElementById("sidebar-repo-name"),
    sidebarVectorBadge: document.getElementById("sidebar-vector-badge"),
    existingReposSelect: document.getElementById("existing-repos-select"),
    filesCountBadge: document.getElementById("files-count-badge"),
    historyList: document.getElementById("history-list"),
    repoFilesList: document.getElementById("repo-files-list"),
    fileSearchInput: document.getElementById("file-search-input"),
    tabBtns: document.querySelectorAll(".sidebar-tab"),
    tabPanes: document.querySelectorAll(".tab-pane"),
    
    // Top Nav
    btnModeIngest: document.getElementById("btn-mode-ingest"),
    btnModeQa: document.getElementById("btn-mode-qa"),
    backendStatusPill: document.getElementById("backend-status-pill"),
    backendStatusText: document.getElementById("backend-status-text"),
    
    // Ingest View
    viewIngest: document.getElementById("view-ingest"),
    ingestForm: document.getElementById("ingest-form"),
    ingestRepoInput: document.getElementById("ingest-repo-input"),
    checkReindex: document.getElementById("check-reindex"),
    btnStartIngest: document.getElementById("btn-start-ingest"),
    btnIngestPaste: document.getElementById("btn-ingest-paste"),
    ingestStepperCard: document.getElementById("ingest-stepper-card"),
    stepperStatusTitle: document.getElementById("stepper-status-title"),
    stepperTimeBadge: document.getElementById("stepper-time-badge"),
    quickRepoChips: document.querySelectorAll(".quick-repo-chip"),
    
    // QA View
    viewQa: document.getElementById("view-qa"),
    qaWelcome: document.getElementById("qa-welcome"),
    welcomeRepoName: document.getElementById("welcome-repo-name"),
    chatMessagesContainer: document.getElementById("chat-messages-container"),
    chatStreamList: document.getElementById("chat-stream-list"),
    chatAnchor: document.getElementById("chat-anchor"),
    agentWorkingCard: document.getElementById("agent-working-card"),
    agentCurrentStage: document.getElementById("agent-current-stage"),
    btnClearChat: document.getElementById("btn-clear-chat"),
    qaForm: document.getElementById("qa-form"),
    qaQueryInput: document.getElementById("qa-query-input"),
    btnSubmitQuery: document.getElementById("btn-submit-query"),
    suggestedQueryCards: document.querySelectorAll(".suggested-query-card"),
    
    // Logs Modal
    btnToggleLogs: document.getElementById("btn-toggle-logs"),
    logsModal: document.getElementById("logs-modal"),
    btnCloseLogs: document.getElementById("btn-close-logs"),
    btnRefreshLogs: document.getElementById("btn-refresh-logs"),
    logsPreContent: document.getElementById("logs-pre-content")
};

// ============================================================================
// THEME MANAGEMENT (Dark Mode / Light Mode)
// ============================================================================
function applyTheme(theme) {
    state.theme = theme;
    elements.root.setAttribute("data-theme", theme);
    localStorage.setItem("rag_theme", theme);
    
    if (theme === "light") {
        elements.themeText.textContent = "Light Mode";
        const hljsLink = document.getElementById("hljs-theme");
        if (hljsLink) {
            hljsLink.href = "https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.8.0/styles/github.min.css";
        }
    } else {
        elements.themeText.textContent = "Dark Mode";
        const hljsLink = document.getElementById("hljs-theme");
        if (hljsLink) {
            hljsLink.href = "https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.8.0/styles/github-dark.min.css";
        }
    }
}

elements.btnThemeToggle.addEventListener("click", () => {
    const nextTheme = state.theme === "dark" ? "light" : "dark";
    applyTheme(nextTheme);
});

// ============================================================================
// MODE & VIEW SWITCHING (Ingest vs Q&A)
// ============================================================================
function setMode(mode) {
    state.currentMode = mode;
    if (mode === "ingest") {
        elements.btnModeIngest.classList.add("active");
        elements.btnModeQa.classList.remove("active");
        elements.viewIngest.classList.add("active");
        elements.viewQa.classList.remove("active");
        setTimeout(() => elements.ingestRepoInput.focus(), 50);
    } else {
        elements.btnModeQa.classList.add("active");
        elements.btnModeIngest.classList.remove("active");
        elements.viewQa.classList.add("active");
        elements.viewIngest.classList.remove("active");
        setTimeout(() => elements.qaQueryInput.focus(), 50);
        scrollChatToBottom();
    }
}

elements.btnModeIngest.addEventListener("click", () => setMode("ingest"));
elements.btnModeQa.addEventListener("click", () => setMode("qa"));
elements.btnNewChat.addEventListener("click", () => {
    setMode("ingest");
    elements.ingestRepoInput.value = "";
    elements.ingestRepoInput.focus();
});

// ============================================================================
// SIDEBAR COLLAPSE & TABS
// ============================================================================
elements.btnCollapseSidebar.addEventListener("click", () => {
    elements.sidebar.classList.toggle("collapsed");
});
elements.btnOpenSidebar.addEventListener("click", () => {
    elements.sidebar.classList.remove("collapsed");
});

elements.tabBtns.forEach(btn => {
    btn.addEventListener("click", () => {
        elements.tabBtns.forEach(b => b.classList.remove("active"));
        elements.tabPanes.forEach(p => p.classList.remove("active"));
        btn.classList.add("active");
        const tabTarget = btn.getAttribute("data-tab");
        document.getElementById(`pane-${tabTarget}`).classList.add("active");
    });
});

// ============================================================================
// BACKEND STATUS & REPO LOADING
// ============================================================================
async function fetchStatus() {
    try {
        const res = await fetch(`${API_BASE}/api/status`);
        if (!res.ok) throw new Error("Status check failed");
        const data = await res.json();
        
        // Update connection status badge
        elements.backendStatusPill.className = "status-pill";
        elements.backendStatusText.textContent = "Agent Ready";
        
        if (data.active_repo_name) {
            updateActiveRepoUI(data.active_repo_name, data.repo_vectors);
        } else {
            elements.sidebarRepoName.textContent = "No repo loaded";
            elements.sidebarVectorBadge.textContent = "Ingest below";
        }
        
        await loadReposList();
        if (data.active_repo_name) {
            await loadRepoDetails();
        }
    } catch (err) {
        console.warn("Backend status poll error:", err);
        elements.backendStatusPill.className = "status-pill status-connecting";
        elements.backendStatusText.textContent = "Connecting (Check FastAPI)";
    }
}

async function loadReposList() {
    try {
        const res = await fetch(`${API_BASE}/api/repos`);
        if (!res.ok) return;
        const data = await res.json();
        const repos = data.repos || [];
        
        elements.existingReposSelect.innerHTML = `<option value="">-- Select Repo --</option>`;
        repos.forEach(repo => {
            const opt = document.createElement("option");
            opt.value = repo.name;
            opt.textContent = `${repo.name} (${repo.vectors} vecs)`;
            if (repo.is_active) opt.selected = true;
            elements.existingReposSelect.appendChild(opt);
        });
    } catch (e) {
        console.warn("Could not load repo list", e);
    }
}

async function loadRepoDetails() {
    try {
        const res = await fetch(`${API_BASE}/api/repo-details`);
        if (!res.ok) return;
        const data = await res.json();
        if (data.active) {
            state.files = data.files || [];
            elements.filesCountBadge.textContent = data.total_files || "0";
            renderFilesList(state.files);
        }
    } catch (e) {
        console.warn("Could not load repo details", e);
    }
}

function updateActiveRepoUI(repoName, vectorCount) {
    state.activeRepoName = repoName;
    state.repoVectors = vectorCount || 0;
    elements.sidebarRepoName.textContent = repoName;
    elements.sidebarVectorBadge.textContent = `${state.repoVectors} vectors indexed`;
    elements.welcomeRepoName.textContent = repoName;
}

// Switch repo from dropdown
elements.existingReposSelect.addEventListener("change", async (e) => {
    const selectedName = e.target.value;
    if (!selectedName) return;
    
    try {
        elements.backendStatusText.textContent = "Switching repo...";
        const res = await fetch(`${API_BASE}/api/select-repo`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ repo_name: selectedName })
        });
        const data = await res.json();
        if (data.success) {
            updateActiveRepoUI(data.repo_name, data.vectors);
            await loadRepoDetails();
            elements.chatStreamList.innerHTML = "";
            elements.qaWelcome.style.display = "block";
            setMode("qa");
        }
    } catch (err) {
        alert("Failed to switch repository: " + err.message);
    } finally {
        elements.backendStatusText.textContent = "Agent Ready";
    }
});

// Render File Tree in Sidebar
function renderFilesList(files) {
    if (!files || files.length === 0) {
        elements.repoFilesList.innerHTML = `<div class="empty-state-text">No source files found.</div>`;
        return;
    }
    
    const filter = (elements.fileSearchInput.value || "").toLowerCase();
    const filtered = files.filter(f => f.path.toLowerCase().includes(filter));
    
    if (filtered.length === 0) {
        elements.repoFilesList.innerHTML = `<div class="empty-state-text">No matches found.</div>`;
        return;
    }

    elements.repoFilesList.innerHTML = filtered.map(f => `
        <div class="file-item-row" title="${f.path}">
            <span class="file-item-path">📄 ${f.path}</span>
            <span class="file-lines-badge">${f.lines || 0}L</span>
        </div>
    `).join("");
}

elements.fileSearchInput.addEventListener("input", () => {
    renderFilesList(state.files);
});

// Quick repo chip click
elements.quickRepoChips.forEach(chip => {
    chip.addEventListener("click", () => {
        const url = chip.getAttribute("data-url");
        elements.ingestRepoInput.value = url;
        elements.ingestRepoInput.focus();
    });
});

// Clipboard paste helper
elements.btnIngestPaste.addEventListener("click", async () => {
    try {
        const text = await navigator.clipboard.readText();
        if (text) {
            elements.ingestRepoInput.value = text;
            elements.ingestRepoInput.focus();
        }
    } catch {
        elements.ingestRepoInput.focus();
    }
});

// ============================================================================
// INGESTION PIPELINE EXECUTION
// ============================================================================
elements.ingestForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const targetUrl = elements.ingestRepoInput.value.trim();
    if (!targetUrl || state.isIngesting) return;
    
    state.isIngesting = true;
    elements.btnStartIngest.disabled = true;
    elements.ingestStepperCard.classList.remove("hidden");
    elements.stepperStatusTitle.textContent = "Resolving & Ingesting Repository...";
    elements.stepperTimeBadge.textContent = "Running";

    const reindex = elements.checkReindex.checked;
    
    // Reset stepper icons
    const stepIds = ["step-clone", "step-chunk", "step-embed", "step-qdrant"];
    stepIds.forEach(id => {
        const el = document.getElementById(id);
        el.className = "step-item";
    });
    
    // Simulate step 1 running
    document.getElementById("step-clone").classList.add("running");
    document.getElementById("step-clone-sub").textContent = "Cloning repository via Git...";

    try {
        const response = await fetch(`${API_BASE}/api/ingest`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ repo_url: targetUrl, reindex: reindex })
        });
        
        if (!response.ok) {
            const errData = await response.json();
            throw new Error(errData.detail || "Ingestion pipeline encountered an error.");
        }
        
        const result = await response.json();
        
        // Mark all steps complete
        stepIds.forEach(id => {
            const el = document.getElementById(id);
            el.className = "step-item completed";
        });
        document.getElementById("step-clone-sub").textContent = "Cloned successfully.";
        document.getElementById("step-chunk-sub").textContent = "AST parsing finished.";
        document.getElementById("step-embed-sub").textContent = "Jina Code embeddings generated.";
        document.getElementById("step-qdrant-sub").textContent = `${result.chunks_indexed} points stored in Qdrant.`;

        elements.stepperStatusTitle.textContent = `✅ Complete: ${result.repo_name}`;
        elements.stepperTimeBadge.textContent = "Indexed";
        elements.stepperTimeBadge.style.color = "var(--accent-green)";

        updateActiveRepoUI(result.repo_name, result.total_vectors);
        await loadReposList();
        await loadRepoDetails();

        // After brief pause, seamlessly switch to QA mode!
        setTimeout(() => {
            setMode("qa");
            elements.ingestStepperCard.classList.add("hidden");
            elements.btnStartIngest.disabled = false;
            state.isIngesting = false;
        }, 1200);

    } catch (err) {
        console.error("Ingestion error:", err);
        elements.stepperStatusTitle.textContent = "❌ Ingestion Failed";
        elements.stepperTimeBadge.textContent = "Error";
        elements.stepperTimeBadge.style.color = "#ef4444";
        alert("Ingestion error: " + err.message);
        elements.btnStartIngest.disabled = false;
        state.isIngesting = false;
    }
});

// ============================================================================
// CODEBASE QUESTION ANSWERING (AGENTIC RAG CHAT)
// ============================================================================

// Auto-expand textarea
elements.qaQueryInput.addEventListener("input", function() {
    this.style.height = "auto";
    this.style.height = Math.min(this.scrollHeight, 120) + "px";
});

// Shift+Enter / Enter handling
elements.qaQueryInput.addEventListener("keydown", function(e) {
    if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        elements.qaForm.requestSubmit();
    }
});

// Suggested queries click
elements.suggestedQueryCards.forEach(card => {
    card.addEventListener("click", () => {
        const query = card.getAttribute("data-query");
        if (query) {
            elements.qaQueryInput.value = query;
            elements.qaForm.requestSubmit();
        }
    });
});

// Clear chat history
elements.btnClearChat.addEventListener("click", async () => {
    elements.chatStreamList.innerHTML = "";
    elements.qaWelcome.style.display = "block";
    try {
        await fetch(`${API_BASE}/api/history/clear`, { method: "POST" });
        state.history = [];
        renderHistoryList();
    } catch {}
});

function scrollChatToBottom() {
    setTimeout(() => {
        elements.chatAnchor.scrollIntoView({ behavior: "smooth" });
    }, 50);
}

// Submit Question
elements.qaForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const query = elements.qaQueryInput.value.trim();
    if (!query || state.isProcessingQuery) return;

    if (!state.activeRepoName) {
        alert("Please ingest or select a repository first before asking questions!");
        setMode("ingest");
        return;
    }

    state.isProcessingQuery = true;
    elements.btnSubmitQuery.disabled = true;
    elements.qaQueryInput.value = "";
    elements.qaQueryInput.style.height = "auto";

    // Hide welcome screen
    elements.qaWelcome.style.display = "none";

    // 1. Append User Message Bubble
    appendUserMessage(query);

    // 2. Show Agent Working Status Card
    elements.agentWorkingCard.classList.remove("hidden");
    elements.agentCurrentStage.textContent = "🤖 RAG Agent: Planning query decomposition...";
    updateAgentStepper(1);
    scrollChatToBottom();

    // Stagger simulated status stages while waiting for agent response
    const stageTimer1 = setTimeout(() => {
        elements.agentCurrentStage.textContent = "🎯 Routing: Determining retrieval tool budget...";
        updateAgentStepper(2);
    }, 1800);
    const stageTimer2 = setTimeout(() => {
        elements.agentCurrentStage.textContent = "🔎 Retrieving: Qdrant vector search & code inspection...";
        updateAgentStepper(3);
    }, 4000);
    const stageTimer3 = setTimeout(() => {
        elements.agentCurrentStage.textContent = "✍️ Synthesizing: Merging sub-answers & reasoning...";
        updateAgentStepper(4);
    }, 8000);

    try {
        const response = await fetch(`${API_BASE}/api/query`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ query: query })
        });

        clearTimeout(stageTimer1);
        clearTimeout(stageTimer2);
        clearTimeout(stageTimer3);

        if (!response.ok) {
            const errData = await response.json();
            throw new Error(errData.detail || "Error answering query.");
        }

        const data = await response.json();
        elements.agentCurrentStage.textContent = "✅ Verification complete!";
        updateAgentStepper(5);

        // Append Assistant Answer Card
        setTimeout(() => {
            elements.agentWorkingCard.classList.add("hidden");
            appendAssistantMessage(data);
            state.history.push({ query: query, answer: data.answer });
            renderHistoryList();
            scrollChatToBottom();
        }, 500);

    } catch (err) {
        clearTimeout(stageTimer1);
        clearTimeout(stageTimer2);
        clearTimeout(stageTimer3);
        console.error("Query error:", err);
        elements.agentWorkingCard.classList.add("hidden");
        appendErrorMessage(err.message);
    } finally {
        state.isProcessingQuery = false;
        elements.btnSubmitQuery.disabled = false;
    }
});

function updateAgentStepper(step) {
    for (let i = 1; i <= 5; i++) {
        const el = document.getElementById(`rag-step-${i}`);
        if (!el) continue;
        if (i < step) {
            el.className = "mini-step done";
        } else if (i === step) {
            el.className = "mini-step active";
        } else {
            el.className = "mini-step";
        }
    }
}

// User Message UI
function appendUserMessage(text) {
    const row = document.createElement("div");
    row.className = "chat-message-row user-row";
    row.innerHTML = `<div class="user-bubble">${escapeHtml(text)}</div>`;
    elements.chatStreamList.appendChild(row);
}

// Assistant Answer UI
function appendAssistantMessage(data) {
    const row = document.createElement("div");
    row.className = "chat-message-row assistant-row";

    // Format markdown
    let formattedAnswer = "";
    if (typeof marked !== "undefined") {
        formattedAnswer = marked.parse(data.answer || "No response generated.");
    } else {
        formattedAnswer = `<p>${escapeHtml(data.answer)}</p>`;
    }

    const plan = data.plan || {};
    const intent = plan.intent || "lookup";
    const subCount = (plan.sub_questions || []).length;
    const verification = data.verification || {};
    const verified = verification.passed ? "Verified Citations" : "Verified with Notes";
    const evidence = data.evidence || "";

    row.innerHTML = `
        <div class="assistant-avatar">🤖</div>
        <div class="assistant-content">
            <div class="answer-card">
                ${formattedAnswer}
            </div>

            <div class="rag-meta-strip">
                <span class="rag-tag tag-intent">Intent: ${intent}</span>
                <span class="rag-tag">${subCount} sub-question(s)</span>
                <span class="rag-tag tag-verify">✅ ${verified}</span>
            </div>

            ${evidence && evidence !== "No tool calls were made." ? `
                <details class="evidence-accordion">
                    <summary class="evidence-summary">🔎 Inspect Agent Tool Calls & Evidence</summary>
                    <pre class="evidence-pre">${escapeHtml(evidence)}</pre>
                </details>
            ` : ""}
        </div>
    `;

    elements.chatStreamList.appendChild(row);

    // Apply code block syntax highlighting
    if (typeof hljs !== "undefined") {
        row.querySelectorAll("pre code").forEach((block) => {
            hljs.highlightElement(block);
        });
    }
}

function appendErrorMessage(errText) {
    const row = document.createElement("div");
    row.className = "chat-message-row assistant-row";
    row.innerHTML = `
        <div class="assistant-avatar" style="background:#ef4444; color:#fff;">⚠️</div>
        <div class="assistant-content">
            <div class="answer-card" style="border-left: 3px solid #ef4444;">
                <p><strong>Error processing question:</strong></p>
                <p style="color:#ef4444;">${escapeHtml(errText)}</p>
            </div>
        </div>
    `;
    elements.chatStreamList.appendChild(row);
    scrollChatToBottom();
}

// Render History in Sidebar
function renderHistoryList() {
    if (state.history.length === 0) {
        elements.historyList.innerHTML = `<div class="empty-state-text">No questions asked yet in this session.</div>`;
        return;
    }

    elements.historyList.innerHTML = state.history.map((item, idx) => `
        <div class="history-item" data-idx="${idx}" title="${escapeHtml(item.query)}">
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"></path></svg>
            <span>${escapeHtml(item.query)}</span>
        </div>
    `).join("");

    elements.historyList.querySelectorAll(".history-item").forEach(item => {
        item.addEventListener("click", () => {
            const idx = parseInt(item.getAttribute("data-idx"), 10);
            const target = state.history[idx];
            if (target) {
                setMode("qa");
                // Scroll to corresponding question
                const bubbles = elements.chatStreamList.querySelectorAll(".user-bubble");
                if (bubbles[idx]) {
                    bubbles[idx].scrollIntoView({ behavior: "smooth", block: "center" });
                }
            }
        });
    });
}

// ============================================================================
// PIPELINE CONSOLE LOGS MODAL
// ============================================================================
async function fetchLogs() {
    try {
        elements.logsPreContent.textContent = "Loading live pipeline logs...";
        const res = await fetch(`${API_BASE}/api/logs`);
        if (!res.ok) throw new Error("Could not fetch logs");
        const data = await res.json();
        const logs = data.logs || [];
        if (logs.length === 0) {
            elements.logsPreContent.textContent = "No log records found yet in logs/pipeline.log.";
        } else {
            elements.logsPreContent.textContent = logs.join("\n");
            elements.logsPreContent.scrollTop = elements.logsPreContent.scrollHeight;
        }
    } catch (e) {
        elements.logsPreContent.textContent = "Failed to load logs: " + e.message;
    }
}

elements.btnToggleLogs.addEventListener("click", () => {
    elements.logsModal.classList.remove("hidden");
    fetchLogs();
});
elements.btnCloseLogs.addEventListener("click", () => {
    elements.logsModal.classList.add("hidden");
});
elements.btnRefreshLogs.addEventListener("click", fetchLogs);

// Utility: HTML Escape
function escapeHtml(str) {
    if (!str) return "";
    return str
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#039;");
}

// ============================================================================
// INITIALIZATION
// ============================================================================
window.addEventListener("DOMContentLoaded", () => {
    applyTheme(state.theme);
    fetchStatus();
    // Refresh status periodically
    setInterval(fetchStatus, 25000);
});
