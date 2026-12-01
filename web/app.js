const state = {
  data: null,
  busy: false,
  toastTimer: null,
};

const APPROVAL_STORAGE_KEY = "review-to-action:last-approval";

function readLocalApproval() {
  try {
    const value = JSON.parse(window.localStorage.getItem(APPROVAL_STORAGE_KEY) || "null");
    return value && typeof value === "object" ? value : null;
  } catch {
    return null;
  }
}

function saveLocalApproval(payloadHash, decision) {
  if (!payloadHash || !decision) return;
  try {
    window.localStorage.setItem(
      APPROVAL_STORAGE_KEY,
      JSON.stringify({ payload_hash: payloadHash, decision }),
    );
  } catch {
    // localStorage can be unavailable in private contexts.
  }
}

function mergeApproval(approval) {
  const local = readLocalApproval();
  if (!local?.decision?.decision) return approval;
  const currentHash = approval?.payloads?.payload_hash;
  if (currentHash && local.payload_hash !== currentHash) return approval;
  const serverLast = approval?.last_decision;
  if (serverLast?.at && local.decision?.at && serverLast.at >= local.decision.at) {
    return approval;
  }
  return { ...approval, last_decision: local.decision };
}

const els = {
  modeBadge: document.getElementById("mode-badge"),
  refresh: document.getElementById("refresh-button"),
  demo: document.getElementById("demo-button"),
  banner: document.getElementById("banner"),
  metrics: document.getElementById("metrics"),
  groundingValue: document.getElementById("grounding-value"),
  groundingCopy: document.getElementById("grounding-copy"),
  groundingMeter: document.getElementById("grounding-meter"),
  insightsWindow: document.getElementById("insights-window"),
  insightsBody: document.getElementById("insights-body"),
  retrievalStatus: document.getElementById("retrieval-status"),
  retrievalBody: document.getElementById("retrieval-body"),
  generationStatus: document.getElementById("generation-status"),
  generationBody: document.getElementById("generation-body"),
  approvalStatus: document.getElementById("approval-status"),
  approvalBody: document.getElementById("approval-body"),
  stages: document.getElementById("stages"),
  artifacts: document.getElementById("artifacts"),
  rootPath: document.getElementById("root-path"),
  toast: document.getElementById("toast"),
  feedbackForm: document.getElementById("feedback-form"),
  feedbackName: document.getElementById("feedback-name"),
  feedbackEmail: document.getElementById("feedback-email"),
  feedbackMessage: document.getElementById("feedback-message"),
  feedbackSubmit: document.getElementById("feedback-submit"),
  feedbackNote: document.getElementById("feedback-note"),
};

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function inlineMarkdown(value) {
  let html = escapeHtml(value);
  html = html.replace(
    /\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g,
    '<a href="$2" target="_blank" rel="noreferrer">$1</a>',
  );
  html = html.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  html = html.replace(/(^|[\s(])_([^_]+)_(?=$|[\s.,;:)])/g, "$1<em>$2</em>");
  return html;
}

function renderMarkdown(markdown) {
  const lines = String(markdown || "").split(/\r?\n/);
  const out = [];
  let listType = null;
  let quotes = [];

  const closeList = () => {
    if (listType) {
      out.push(`</${listType}>`);
      listType = null;
    }
  };
  const flushQuotes = () => {
    if (quotes.length) {
      out.push(`<blockquote>${quotes.map((line) => `<p>${inlineMarkdown(line)}</p>`).join("")}</blockquote>`);
      quotes = [];
    }
  };

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) {
      closeList();
      flushQuotes();
      continue;
    }
    if (line.startsWith(">")) {
      closeList();
      quotes.push(line.replace(/^>\s?/, ""));
      continue;
    }
    flushQuotes();
    if (line.startsWith("# ")) {
      closeList();
      out.push(`<h3>${inlineMarkdown(line.slice(2))}</h3>`);
    } else if (line.startsWith("## ")) {
      closeList();
      out.push(`<h4>${inlineMarkdown(line.slice(3))}</h4>`);
    } else if (line.startsWith("### ")) {
      closeList();
      out.push(`<h5>${inlineMarkdown(line.slice(4))}</h5>`);
    } else if (line.startsWith("- ")) {
      if (listType !== "ul") {
        closeList();
        out.push('<ul class="md-list">');
        listType = "ul";
      }
      out.push(`<li>${inlineMarkdown(line.slice(2))}</li>`);
    } else {
      const numbered = line.match(/^(\d+)\.\s+(.+)$/);
      if (numbered) {
        if (listType !== "ol") {
          closeList();
          out.push('<ol class="md-list">');
          listType = "ol";
        }
        out.push(`<li>${inlineMarkdown(numbered[2])}</li>`);
      } else {
        closeList();
        out.push(`<p>${inlineMarkdown(line)}</p>`);
      }
    }
  }
  closeList();
  flushQuotes();
  return out.join("");
}

function formatNumber(value) {
  return new Intl.NumberFormat().format(Number(value || 0));
}

function formatBytes(value) {
  const bytes = Number(value || 0);
  if (!bytes) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  const index = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
  const size = bytes / Math.pow(1024, index);
  return `${size.toFixed(index === 0 ? 0 : 1)} ${units[index]}`;
}

function shortenPath(path) {
  const root = state.data?.app?.root;
  if (root && path && path.startsWith(root)) {
    return `…${path.slice(root.length)}`;
  }
  return path || "";
}


function showBanner(message, isError = false) {
  if (!message) {
    els.banner.classList.add("hidden");
    els.banner.textContent = "";
    return;
  }
  els.banner.textContent = message;
  els.banner.classList.toggle("error", isError);
  els.banner.classList.remove("hidden");
}

function toast(message, isError = false) {
  window.clearTimeout(state.toastTimer);
  els.toast.textContent = message;
  els.toast.classList.toggle("error", isError);
  els.toast.classList.add("show");
  state.toastTimer = window.setTimeout(() => {
    els.toast.classList.remove("show");
  }, 3800);
}

function setBusy(busy, label = "") {
  state.busy = busy;
  els.refresh.disabled = busy;
  els.demo.disabled = busy;
  els.demo.textContent = busy && label === "demo" ? "Loading…" : "Load demo";
  document.querySelectorAll("[data-stage]").forEach((button) => {
    button.disabled = busy || button.dataset.disabled === "true";
    if (busy && button.dataset.stage === label) {
      button.textContent = "Running…";
    } else if (!busy) {
      button.textContent = button.dataset.label || "Run";
    }
  });
  document.querySelectorAll("[data-decision]").forEach((button) => {
    button.disabled = busy;
    if (busy && label === "approve") {
      button.textContent = "Working…";
    }
  });
  if (els.feedbackSubmit) {
    els.feedbackSubmit.disabled = busy;
  }
}

async function request(path, options = {}) {
  const response = await fetch(path, {
    cache: "no-store",
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  let payload = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }
  if (!response.ok) {
    const message = payload?.error || `Request failed (${response.status})`;
    throw new Error(message);
  }
  return payload;
}

async function refresh({ quiet = false } = {}) {
  try {
    const data = await request("/api/status");
    render(data);
    if (!quiet) showBanner("");
  } catch (error) {
    showBanner(`Could not load status: ${error.message}`, true);
  }
}

function render(data) {
  state.data = data;
  const app = data.app || {};
  const settings = data.settings || {};
  const counts = data.counts || {};
  const retrieval = data.retrieval;
  const insights = data.insights;
  const need = Number(settings.min_official_sources || 0);
  const official = Number(counts.official_sources || 0);

  els.modeBadge.textContent = app.demo ? "Demo data" : "Workspace";
  els.modeBadge.className = `badge ${app.demo ? "badge-warning" : "badge-ok"}`;

  const warnings = Array.isArray(app.warnings) ? app.warnings : [];
  if (warnings.length) {
    showBanner(warnings.join(" · "), true);
  } else {
    showBanner("");
  }

  const required = Math.max(need, 1);
  const grounded = Boolean(retrieval?.sufficient);
  els.groundingValue.textContent = `${official} / ${required}`;
  els.groundingCopy.textContent = retrieval
    ? grounded
      ? "Enough distinct official sources were retrieved for the explainer."
      : `Retrieval status: ${retrieval.status}. The explainer is blocked.`
    : "Retrieval has not run yet. Load the demo or run the retrieve stage.";
  els.groundingMeter.style.width = `${Math.min(100, (official / required) * 100)}%`;

  renderMetrics(data);
  renderInsights(insights);
  renderRetrieval(retrieval, data.source_urls || []);
  renderGeneration(data.generation || {});
  renderApproval(mergeApproval(data.approval || {}));
  renderStages(data.stages || [], Boolean(app.hosted));
  renderArtifacts(data.artifacts || {});
  els.rootPath.textContent = app.root ? `Root: ${shortenPath(app.root)}` : "";
}

function metric(label, value, detail, warn = false) {
  return `
    <article class="metric ${warn ? "warn" : ""}">
      <span class="metric-label">${escapeHtml(label)}</span>
      <strong class="metric-value">${escapeHtml(value)}</strong>
      <span class="metric-detail">${escapeHtml(detail)}</span>
    </article>
  `;
}

function renderMetrics(data) {
  const counts = data.counts || {};
  const settings = data.settings || {};
  const retrieval = data.retrieval;
  const insights = data.insights;
  const fee = insights?.fee_issue;
  const distinct = retrieval?.distinct_source_count ?? 0;
  const officialNeed = Number(settings.min_official_sources || 0);
  const officialCount = Number(counts.official_sources || 0);
  const notEnough = Boolean(retrieval) && officialCount < officialNeed;

  els.metrics.innerHTML = [
    metric(
      "Fee issue",
      fee?.name || "Not detected",
      fee?.mention_count ? `${formatNumber(fee.mention_count)} mentions` : "Awaiting insights.json",
      !fee && Boolean(insights),
    ),
    metric(
      "Official sources",
      `${officialCount} / ${officialNeed || "—"}`,
      "Minimum required for grounding",
      notEnough,
    ),
    metric(
      "Retrieved chunks",
      formatNumber(counts.retrieved_chunks),
      `${formatNumber(distinct)} distinct source${Number(distinct) === 1 ? "" : "s"}`,
      Boolean(retrieval) && !retrieval.sufficient,
    ),
    metric(
      "Vector store",
      formatNumber(counts.vectors),
      `${settings.embedding_dimension || "—"}-dim · ${settings.vector_backend || "auto"}`,
      Number(counts.vectors) === 0,
    ),
  ].join("");
}

function renderInsights(insights) {
  if (!insights) {
    els.insightsWindow.textContent = "";
    els.insightsBody.innerHTML = `
      <div class="empty">
        <strong>No insights yet.</strong><br />
        Load the demo corpus or add <code>outputs/insights.json</code>, then refresh.
      </div>
    `;
    return;
  }

  const windowInfo = insights.review_window || {};
  els.insightsWindow.textContent = windowInfo.count
    ? `${formatNumber(windowInfo.count)} reviews · ${windowInfo.start || "?"} to ${windowInfo.end || "?"}`
    : "";

  const fee = insights.fee_issue;
  const themes = Array.isArray(insights.themes) ? insights.themes : [];
  const quotes = Array.isArray(insights.quotes) ? insights.quotes : [];

  const themeHtml = themes.length
    ? themes
        .map(
          (theme) => `
          <li class="theme-chip">
            <strong>${escapeHtml(theme.label || theme.theme || "Theme")}</strong>
            <span>
              ${formatNumber(theme.review_count || 0)} reviews
              ${theme.share ? ` · ${Math.round(Number(theme.share) * 100)}%` : ""}
              ${theme.avg_rating ? ` · ${Number(theme.avg_rating).toFixed(1)}★` : ""}
            </span>
          </li>
        `,
        )
        .join("")
    : `<li class="muted">No themes in insights.</li>`;

  const quoteHtml = quotes.length
    ? quotes
        .map(
          (quote) => `
          <blockquote class="quote">
            <p>“${escapeHtml(quote.text || "")}”</p>
            <footer>
              ${escapeHtml(quote.theme || "Review")}
              ${quote.date ? ` · ${escapeHtml(quote.date)}` : ""}
              ${quote.rating ? ` · ${escapeHtml(quote.rating)}★` : ""}
            </footer>
          </blockquote>
        `,
        )
        .join("")
    : `<p class="muted">No quotes in insights.</p>`;

  els.insightsBody.innerHTML = `
    ${insights.demo ? `<div class="demo-note">${escapeHtml(insights.demo_note || "Demo data.")}</div>` : ""}
    <div class="fee-card">
      <span class="eyebrow">Detected fee issue</span>
      <strong>${escapeHtml(fee?.name || "No dominant fee confusion")}</strong>
      <p>${escapeHtml(fee?.confusion_summary || "The explainer is skipped when no fee issue is detected.")}</p>
    </div>
    <h3>Top themes</h3>
    <ul class="theme-list">${themeHtml}</ul>
    <h3>Supporting quotes</h3>
    <div class="quote-list">${quoteHtml}</div>
  `;
}

function renderRetrieval(retrieval, sourceUrls = []) {
  if (!retrieval) {
    els.retrievalStatus.textContent = "Not run";
    els.retrievalStatus.className = "badge";
    const sourceList = sourceUrls.length
      ? `<div class="source-list">${sourceUrls
          .map(
            (url) => `
          <div class="source-item">
            <div><strong>Curated source</strong><a href="${escapeHtml(url)}" target="_blank" rel="noreferrer">${escapeHtml(url)}</a></div>
            <span class="badge">Queued</span>
          </div>`,
          )
          .join("")}</div>`
      : `<div class="empty">No retrieval yet. Load the demo or run the retrieve stage.</div>`;
    els.retrievalBody.innerHTML = sourceList;
    return;
  }

  const sufficient = Boolean(retrieval.sufficient);
  els.retrievalStatus.textContent = sufficient ? "Grounded" : retrieval.status || "Blocked";
  els.retrievalStatus.className = `badge ${sufficient ? "badge-ok" : "badge-danger"}`;

  const official = Array.isArray(retrieval.official_sources)
    ? retrieval.official_sources
    : [];
  const chunks = Array.isArray(retrieval.chunks) ? retrieval.chunks : [];
  const warnings = Array.isArray(retrieval.warnings) ? retrieval.warnings : [];

  const officialHtml = official.length
    ? official
        .map(
          (source) => `
        <div class="source-item">
          <div>
            <strong>${escapeHtml(source.title || "Official source")}</strong>
            <a href="${escapeHtml(source.source_url)}" target="_blank" rel="noreferrer">${escapeHtml(source.source_url)}</a>
          </div>
          <span class="badge badge-ok">Official</span>
        </div>
      `,
        )
        .join("")
    : `<div class="empty">No official sources were retrieved.</div>`;

  const chunkHtml = chunks.length
    ? chunks
        .map(
          (chunk) => `
        <article class="chunk">
          <div class="chunk-head">
            <strong>${escapeHtml(chunk.title || chunk.chunk_id || "Chunk")}</strong>
            <span class="badge ${chunk.official ? "badge-ok" : ""}">${chunk.official ? "Official" : "Supporting"}</span>
          </div>
          <p>${escapeHtml(chunk.text || "")}</p>
          <div class="chunk-meta">
            <span>Score ${(Number(chunk.score || 0) * 100).toFixed(1)}%</span>
            <span>${escapeHtml(chunk.metadata?.source_type || "source")}</span>
            <a href="${escapeHtml(chunk.source_url || "#")}" target="_blank" rel="noreferrer">${escapeHtml(chunk.citation || chunk.source_url || "citation")}</a>
          </div>
        </article>
      `,
        )
        .join("")
    : `<div class="empty">No chunks selected.</div>`;

  els.retrievalBody.innerHTML = `
    <div class="fee-card">
      <span class="eyebrow">Query</span>
      <p>${escapeHtml(retrieval.query || "—")}</p>
    </div>
    <h3>Official sources</h3>
    <div class="source-list">${officialHtml}</div>
    <h3 style="margin-top: 1.1rem">Retrieved chunks</h3>
    <div class="chunk-list">${chunkHtml}</div>
    ${warnings.length ? `<ul class="warning-list">${warnings.map((warning) => `<li>${escapeHtml(warning)}</li>`).join("")}</ul>` : ""}
  `;
}

function renderGeneration(generation) {
  const manifest = generation.manifest;
  const pulse = generation.pulse_markdown;
  const explainer = generation.explainer_markdown;
  const hasArtifacts = Boolean(manifest || pulse || explainer);

  if (!hasArtifacts) {
    els.generationStatus.textContent = "Not run";
    els.generationStatus.className = "badge";
    els.generationBody.innerHTML = `
      <div class="empty">
        Generation has not run. Load the demo or run the generate stage.
      </div>
    `;
    return;
  }

  const status = manifest?.status || generation.status || "unknown";
  const ok = status === "ok";
  const pulseOnly = status === "pulse_only";
  const label = ok ? "Ready" : pulseOnly ? "Pulse only" : "Blocked";
  els.generationStatus.textContent = label;
  els.generationStatus.className = `badge ${ok ? "badge-ok" : pulseOnly ? "badge-warning" : "badge-danger"}`;

  const warnings = Array.isArray(manifest?.warnings) ? manifest.warnings : [];
  const pulseIssues = Array.isArray(manifest?.pulse?.issues) ? manifest.pulse.issues : [];
  const explainerIssues = Array.isArray(manifest?.explainer?.issues)
    ? manifest.explainer.issues
    : [];
  const feeIssue = manifest?.fee_issue || "—";
  const pulseWords = Number(manifest?.pulse?.word_count || 0);
  const bulletCount = Number(manifest?.explainer?.bullet_count || 0);

  const pulseHtml = pulse
    ? `
      <article class="artifact-block">
        <header>
          <h3>Weekly pulse</h3>
          <span class="badge">${formatNumber(pulseWords)} words · limit 250</span>
        </header>
        <div class="markdown">${renderMarkdown(pulse)}</div>
      </article>
    `
    : `<div class="empty">Pulse was not generated.</div>`;

  const explainerHtml = explainer
    ? `
      <article class="artifact-block">
        <header>
          <h3>Fee explainer</h3>
          <span class="badge">${formatNumber(bulletCount)} bullets · 2 sources</span>
        </header>
        <div class="markdown">${renderMarkdown(explainer)}</div>
      </article>
    `
    : `
      <div class="empty">
        <strong>Explainer blocked.</strong><br />
        It requires a detected fee issue and at least two official retrieved sources.
      </div>
    `;

  const issueList = [...pulseIssues, ...explainerIssues];
  els.generationBody.innerHTML = `
    <div class="fee-card">
      <span class="eyebrow">Generation status</span>
      <strong>${escapeHtml(status)}</strong>
      <p>Fee issue: ${escapeHtml(feeIssue)}</p>
    </div>
    ${
      warnings.length
        ? `<ul class="warning-list">${warnings.map((warning) => `<li>${escapeHtml(warning)}</li>`).join("")}</ul>`
        : ""
    }
    ${
      issueList.length
        ? `<ul class="warning-list">${issueList.map((issue) => `<li>${escapeHtml(issue)}</li>`).join("")}</ul>`
        : ""
    }
    <div class="generation-grid">
      ${pulseHtml}
      ${explainerHtml}
    </div>
  `;
}

function renderApproval(approval) {
  const available = Boolean(approval.available);
  const payloads = approval.payloads;
  const last = approval.last_decision;
  const lastDecision = last?.decision;
  const ready = available && !lastDecision;
  const badgeLabel = lastDecision
    ? lastDecision === "APPROVED"
      ? "Approved"
      : "Rejected"
    : available
      ? "Ready for review"
      : "Blocked";
  els.approvalStatus.textContent = badgeLabel;
  els.approvalStatus.className = `badge ${
    lastDecision === "APPROVED"
      ? "badge-ok"
      : lastDecision === "REJECTED"
        ? "badge-danger"
        : available
          ? "badge-warning"
          : ""
  }`;

  if (!available && !last) {
    els.approvalBody.innerHTML = `
      <div class="empty">
        <strong>Approval locked.</strong><br />
        ${escapeHtml(approval.reason || "Generate a valid pulse and explainer first.")}
      </div>
    `;
    return;
  }

  const doc = payloads?.doc || {};
  const email = payloads?.email || {};
  const sourceLinks = Array.isArray(doc.source_links) ? doc.source_links : [];
  const actions = Array.isArray(last?.actions) ? last.actions : [];
  const themeChips = Array.isArray(doc.top_themes) && doc.top_themes.length
    ? doc.top_themes.map((theme) => `<span class="theme-chip mini">${escapeHtml(theme)}</span>`).join("")
    : `<span class="muted">No themes available</span>`;

  const actionHtml = actions.length
    ? `
      <ul class="action-results">
        ${actions
          .map(
            (action) => `
          <li>
            <span class="badge ${action.ok ? "badge-ok" : "badge-danger"}">${action.ok ? "Success" : "Failed"}</span>
            <strong>${escapeHtml(action.name)}</strong>
            <span>${escapeHtml(action.detail || "")}</span>
            ${action.link ? `<code>${escapeHtml(action.link)}</code>` : ""}
          </li>
        `,
          )
          .join("")}
      </ul>
    `
    : "";

  const decisionHtml = last
    ? `
      <div class="decision-card ${lastDecision === "APPROVED" ? "approved" : "rejected"}">
        <div>
          <span class="eyebrow">Last decision</span>
          <strong>${escapeHtml(lastDecision || "unknown")}</strong>
          <p>${escapeHtml(last.at || "")} · ${escapeHtml(last.approver || "local")}</p>
        </div>
        ${actionHtml}
      </div>
    `
    : "";

  const warningHtml = approval.stale
    ? `<ul class="warning-list"><li>Artifacts changed since the last decision; review the payloads again.</li></ul>`
    : !available
      ? `<ul class="warning-list"><li>${escapeHtml(approval.reason || "Approval unavailable.")}</li></ul>`
      : "";

  els.approvalBody.innerHTML = `
    <div class="approval-grid">
      <article class="approval-card">
        <div class="approval-card-head">
          <div>
            <span class="eyebrow">Doc entry payload</span>
            <h3>Notes / Doc append</h3>
          </div>
          <span class="badge">${formatNumber((doc.explanation_bullets || []).length)} bullets</span>
        </div>
        <p><strong>Date:</strong> ${escapeHtml(doc.date || "—")}</p>
        <p><strong>Fee issue:</strong> ${escapeHtml(doc.identified_fee_issue || "—")}</p>
        <div class="approval-themes">${themeChips}</div>
        <div class="source-list compact">
          ${sourceLinks
            .map(
              (link) => `
            <div class="source-item">
              <div>
                <strong>${escapeHtml(link.title || "Official source")}</strong>
                <a href="${escapeHtml(link.url || "#")}" target="_blank" rel="noreferrer">${escapeHtml(link.url || "")}</a>
              </div>
            </div>
          `,
            )
            .join("")}
        </div>
      </article>

      <article class="approval-card">
        <div class="approval-card-head">
          <div>
            <span class="eyebrow">Email payload</span>
            <h3>Gmail draft only</h3>
          </div>
          <span class="badge badge-warning">Not sent</span>
        </div>
        <p><strong>Subject:</strong> ${escapeHtml(email.subject || "—")}</p>
        <p>${escapeHtml((email.body || "").slice(0, 260))}${(email.body || "").length > 260 ? "…" : ""}</p>
        <p class="muted">Approval creates a draft only. This client has no send path.</p>
      </article>
    </div>

    <details class="payload-details">
      <summary>Preview exact payloads</summary>
      <pre class="payload-pre">${escapeHtml(JSON.stringify(payloads || {}, null, 2))}</pre>
    </details>

    ${warningHtml}
    ${decisionHtml}

    ${
      available
        ? `
      <div class="approval-actions">
        <button class="button button-primary" type="button" data-decision="APPROVED" ${ready ? "" : ""}>
          Approve and run both actions
        </button>
        <button class="button button-ghost" type="button" data-decision="REJECTED">
          Reject — run zero actions
        </button>
      </div>
    `
        : ""
    }
  `;
}

function renderStages(stages, hosted = false) {
  if (!stages.length) {
    els.stages.innerHTML = `<div class="empty">No stage data.</div>`;
    return;
  }

  els.stages.innerHTML = stages
    .map((stage) => {
      const stateClass = stage.done ? "done" : stage.implemented ? "" : "pending";
      const hostedStage = ["retrieve", "generate"].includes(stage.id);
      const runnable =
        stage.implemented && stage.id !== "approve" && (!hosted || hostedStage);
      const label = stage.done ? "Re-run" : "Run";
      const disabled = runnable ? "false" : "true";
      return `
        <div class="stage ${stateClass}">
          <span class="stage-dot" aria-hidden="true"></span>
          <div>
            <div class="stage-title">${escapeHtml(stage.label)}</div>
            <div class="stage-detail">${escapeHtml(stage.detail)}</div>
          </div>
          <div class="stage-actions">
            ${stage.done ? `<span class="badge badge-ok">Done</span>` : ""}
            ${
              stage.implemented
                ? `<button class="button button-ghost button-small" type="button" data-stage="${escapeHtml(
                    stage.id,
                  )}" data-label="${escapeHtml(label)}" data-disabled="${disabled}" ${
                    disabled === "true" ? "disabled" : ""
                  }>${escapeHtml(label)}</button>`
                : `<span class="badge badge-warning">Pending</span>`
            }
          </div>
        </div>
      `;
    })
    .join("");
}

function renderArtifacts(artifacts) {
  const entries = Object.entries(artifacts);
  if (!entries.length) {
    els.artifacts.innerHTML = `<div class="empty">No artifacts.</div>`;
    return;
  }

  els.artifacts.innerHTML = entries
    .map(([name, artifact]) => {
      const label = name.replaceAll("_", " ");
      return `
        <div class="artifact">
          <div>
            <span class="artifact-name">${escapeHtml(label)}</span>
            <span class="artifact-path" title="${escapeHtml(artifact.path)}">${escapeHtml(
              shortenPath(artifact.path),
            )}</span>
          </div>
          <div class="artifact-meta">
            ${artifact.exists ? `${formatBytes(artifact.size_bytes)}` : "missing"}
          </div>
        </div>
      `;
    })
    .join("");
}

async function runStage(stage) {
  if (state.busy) return;
  setBusy(true, stage);
  try {
    const payload = await request("/api/run", {
      method: "POST",
      body: JSON.stringify({ stage }),
    });
    if (payload.status) {
      render(payload.status);
    }
    const summary = payload.summary || {};
    if (payload.ok) {
      toast(`${stage} completed`);
    } else {
      const message = summary.error || summary.status || `exit code ${payload.code}`;
      toast(`${stage} failed: ${message}`, true);
    }
    await refresh({ quiet: true });
  } catch (error) {
    toast(`${stage} failed: ${error.message}`, true);
  } finally {
    setBusy(false);
  }
}

async function submitDecision(decision) {
  if (state.busy) return;
  setBusy(true, "approve");
  try {
    const payload = await request("/api/approve", {
      method: "POST",
      body: JSON.stringify({ decision }),
    });
    const entry = payload.summary?.decision;
    if (entry?.decision) {
      saveLocalApproval(payload.summary?.payload_hash, entry);
    }
    if (payload.status) {
      render(payload.status);
    }
    const decisionResult = entry?.decision || decision;
    const actions = payload.summary?.actions || [];
    if (payload.ok) {
      toast(
        decisionResult === "APPROVED"
          ? `Approved; ${actions.length} action(s) executed`
          : "Rejected; zero actions executed",
      );
    } else {
      toast(payload.summary?.error || "Approval failed", true);
    }
    await refresh({ quiet: true });
  } catch (error) {
    toast(`Approval failed: ${error.message}`, true);
  } finally {
    setBusy(false);
  }
}

async function loadDemo() {
  if (state.busy) return;
  setBusy(true, "demo");
  try {
    const payload = await request("/api/demo", { method: "POST", body: "{}" });
    if (payload.status) {
      render(payload.status);
    }
    toast("Demo corpus loaded; pulse and explainer generated");
    await refresh({ quiet: true });
  } catch (error) {
    toast(`Demo failed: ${error.message}`, true);
  } finally {
    setBusy(false);
  }
}

async function submitFeedback(event) {
  event.preventDefault();
  if (state.busy) return;
  const message = els.feedbackMessage.value.trim();
  if (!message) return;
  setBusy(true, "feedback");
  els.feedbackSubmit.textContent = "Sending…";
  els.feedbackNote.textContent = "Sending feedback…";
  try {
    const payload = await request("/api/feedback", {
      method: "POST",
      body: JSON.stringify({
        name: els.feedbackName.value.trim(),
        email: els.feedbackEmail.value.trim(),
        message,
        page: window.location.pathname,
      }),
    });
    els.feedbackForm.reset();
    els.feedbackNote.textContent =
      payload.source === "n8n" ? "Sent to n8n webhook." : "Saved locally.";
    toast("Feedback submitted");
  } catch (error) {
    els.feedbackNote.textContent = `Failed: ${error.message}`;
    toast(`Feedback failed: ${error.message}`, true);
  } finally {
    els.feedbackSubmit.textContent = "Send feedback";
    setBusy(false);
  }
}

els.refresh.addEventListener("click", () => refresh());
els.demo.addEventListener("click", loadDemo);
els.stages.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-stage]");
  if (button && !button.disabled) {
    runStage(button.dataset.stage);
  }
});
els.approvalBody.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-decision]");
  if (button && !button.disabled) {
    submitDecision(button.dataset.decision);
  }
});
if (els.feedbackForm) {
  els.feedbackForm.addEventListener("submit", submitFeedback);
}

refresh();
window.setInterval(() => {
  if (!state.busy) refresh({ quiet: true });
}, 15000);
