# Architecture: Review-to-Action Workflow

> Derived from `PRD.md` (Milestone 5). This document describes how the Weekly Product Pulse + Fee Explainer workflow is built, the component boundaries, data contracts, safety controls, and operational concerns.

## 1. Purpose and Scope

The system turns 8–12 weeks of public app reviews into two grounded artifacts:

1. A **Weekly Product Pulse** (internal, ≤250 words).
2. A **Fee Explainer** (customer-facing support snippet, ≤6 bullets, 2 official sources).

After an **explicit human approval**, it appends the result to a Notes/Doc and creates an email **draft** (never sends).

**In scope:** batch CSV ingestion, theme clustering, quote extraction, fee-confusion detection, constrained generation, approval gate, two MCP write actions, audit logging.

**Out of scope:** live scraping, real-time monitoring, auto-send, dashboards, multi-product support, multilingual analysis, financial/legal advice.

## 2. Architecture Overview

The system is a **batch, single-run pipeline** with a hard human-in-the-loop barrier between "read/compute" and "write". All write actions are downstream of the approval gate.

```mermaid
flowchart TD
    CSV[Reviews CSV] --> ING[Ingestion & Validation]
    ING --> INTEL[Review Intelligence]
    INTEL --> INS[(insights.json)]
    INS --> GEN[Generation]
    GEN --> VAL[Limit & Schema Validators]
    VAL --> PULSE[weekly_pulse.md]
    VAL --> FEE[fee_explainer.md]
    PULSE --> GATE{Approval Gate}
    FEE --> GATE
    GATE -- Approve --> MCP[MCP Actions]
    GATE -- Reject/None --> STOP[Stop + audit]
    MCP --> DOC[Append to Google Doc / Notion]
    MCP --> MAIL[Create Gmail Draft]
    DOC --> LOG[(audit.log)]
    MAIL --> LOG
    STOP --> LOG
```

### Architectural principles

| Principle | How it is enforced |
|---|---|
| Grounding over generation | Counts, shares, and quotes are computed/selected in code; the LLM labels and phrases, it does not invent numbers. |
| Verbatim evidence | Quotes are chosen by `row_id` index and string-matched back to the CSV. |
| Write isolation | The MCP client is only reachable after approval returns `APPROVED`. |
| Deterministic limits | Word/bullet counts enforced by code, not by prompt alone. |
| Least privilege | Email scope is draft/compose only; no send scope requested. |
| Recoverability | Every MCP failure degrades to local `.md` artifacts + copy-ready text. |
| Auditability | Each run writes a structured local audit record. |

## 3. Component Breakdown

The pipeline is a set of small, independently testable modules orchestrated by a thin CLI. Module names map to the PRD's suggested repo structure.

### 3.1 Orchestrator (`src/main.py` / CLI)

- Runs the stages in order: ingest → intelligence → generate → validate → approve → act → report.
- Owns run-level config (product, date window, output paths, model settings).
- Computes a stable **input hash** (e.g., SHA-256 of normalized CSV) used in the audit log.
- Does not contain business logic; delegates to modules.
- Exposes a single command (e.g., `python -m src.main --reviews data/reviews_sample.csv`).

### 3.2 Ingestion & Validation (`src/ingest.py`)

Responsibilities:

- Load CSV with required columns `date`, `rating`, `review_text`; optional `author`, `version`, `source`.
- Fail fast with a clear message if required columns are missing; warn (not fail) on optional ones.
- Validate the time window spans 8–12 weeks; warn if outside.
- Clean: drop empty/duplicate `review_text`, trim whitespace, parse/normalize dates, coerce and range-check `rating` (1–5).
- Assign a stable `row_id` to every surviving review for downstream traceability.
- **PII stripping** on quote-bound text: redact names, phone numbers, emails, account/folio IDs via regex + heuristics before any text leaves the module.
- Emit a normalized in-memory `DataFrame` plus a validation report (counts dropped, warnings).

Output: cleaned review set + window metadata `{start, end, count}`.

### 3.3 Review Intelligence (`src/cluster.py`)

Three sub-steps, all operating on the cleaned reviews.

**a) Theme clustering (FR-1.4, FR-1.5)**

- Embed review text (local or API embedding model).
- Cluster into **at most 5** themes (e.g., HDBSCAN for automatic count, or KMeans with k chosen ≤5).
- Label each cluster via a low-temperature LLM call constrained to a short label + one-line description.
- Compute per-theme `count`, `share`, and `avg_rating` **in code**.
- Rank the **top 3** by volume, tie-break by lower average rating.

**b) Quote extraction (FR-1.6)**

- For each top theme, select **one verbatim quote** by `row_id` (closest to centroid or highest-signal match).
- Enforce ≤30 words, attaching `date` and `rating`.
- Verify each quote is an exact substring of the original CSV row after trimming. No paraphrase, no smoothing.

**c) Fee-confusion detection (FR-1.7)**

- Candidate generation: keyword/lexicon match on fee terms (e.g., "exit load", "charge", "deducted", "fee") plus embedding similarity to a fee-confusion query.
- LLM classification over candidate reviews (low temperature, structured output) to identify **one** recurring misunderstanding.
- Compute `mention_count` in code; require **≥2 supporting quotes** (may reuse quote rows).
- Produce a one-line `confusion_summary`.
- If no fee reaches a minimum mention threshold, emit `fee_issue = null` and a "no dominant fee confusion" status instead of forcing a result (PRD risk mitigation).

Output: `outputs/insights.json` conforming to the PRD schema.

### 3.4 Generation (`src/generate.py`)

Two generators share a common LLM client configured with low temperature and strict structured prompting.

**Weekly Product Pulse (FR-2.1 – FR-2.4)**

- Input is **only** `insights.json` (plus the product name), so the model cannot introduce unsupported stats.
- Produces sections: Top themes, Supporting quotes, Key observation, exactly 3 action ideas.
- Exactly 3 actions; each phrased as specific and owner-assignable.
- Rendered to `outputs/weekly_pulse.md`.

**Fee Explainer (FR-3.1 – FR-3.5)**

- Fee explained is **forced** to `fee_issue.name`; the generator cannot choose a different fee.
- Bullets use neutral, facts-only tone; no promises, advice, or blame.
- Facts are grounded in retrieved official content (see 3.5 Sources); exactly 2 official links.
- Ends with `Last checked: <YYYY-MM-DD>`.
- Rendered to `outputs/fee_explainer.md`, written to be paste-ready for support macros.

### 3.5 Sources & Retrieval (`src/sources.py`)

- Maintains `SOURCES.md` (4–6 curated URLs, at least 2 official).
- At generation time, fetches the 2 official URLs, verifies reachability (HTTP 200), and extracts relevant fee facts.
- If a source is unreachable, mark it and fall back to the next curated official source; if none are reachable, fail the explainer step loudly rather than inventing facts.
- Records which URLs were cited and their check timestamp.

### 3.6 Validators (`src/validate.py`)

Programmatic checks that gate the approval UI. A failing artifact cannot proceed to approval without correction or one regeneration pass.

| Check | Rule |
|---|---|
| Pulse word count | ≤250 words (100% of runs). |
| Pulse actions | Exactly 3 action ideas. |
| Explainer bullets | ≤6 bullets. |
| Explainer sources | Exactly 2 links, both reachable at generation time. |
| Freshness stamp | `Last checked: YYYY-MM-DD` present. |
| Fee linkage | Explainer fee equals `insights.fee_issue.name`. |
| Grounding | Every number/theme/quote in the pulse traces to `insights.json`; quotes string-match the CSV. |

On failure: regenerate once with the violation appended to the prompt, then re-validate. A second failure blocks approval and surfaces the error.

### 3.7 Approval Gate (`src/approval.py`)

The write barrier. Two supported implementations (PRD allows either):

- **CLI:** prints both rendered payloads and requires a typed `APPROVE`.
- **UI modal:** renders preview with Approve / Reject buttons.

Contract:

- Runs **after** validation succeeds.
- Shows the exact doc payload and the exact email payload.
- Approve → returns `APPROVED` and releases the MCP client.
- Reject / no response / timeout → returns `REJECTED`; **zero** MCP calls are made.
- The decision is recorded in the audit log with timestamp.

### 3.8 MCP Actions (`src/mcp_actions.py`)

A thin client exposing exactly two tools. It is constructed only when approval returns `APPROVED`.

| Tool | Target | Payload |
|---|---|---|
| `append_to_doc` | Google Docs or Notion | `{date, top_themes, weekly_pulse, identified_fee_issue, explanation_bullets, source_links}` |
| `create_email_draft` | Gmail (draft only) | Subject: `Weekly Product Pulse + Customer Clarification — <date>`; body: pulse + fee explanation snippet |

Behavior:

- Each action is independent; one failure does not suppress the other's result.
- Returns per-action result: success with link/ID, or a structured error.
- **No send path exists** in the client (draft scope only).
- On connector/auth failure, fall back to saving both artifacts locally and print copy-ready text.

### 3.9 Audit & Observability (`src/audit.py`)

Writes `logs/audit.log` as JSON Lines, one record per run:

```json
{
  "timestamp": "ISO-8601",
  "input_hash": "sha256:...",
  "review_window": {"start": "", "end": "", "count": 0},
  "outputs": {"insights": "outputs/insights.json", "pulse": "outputs/weekly_pulse.md", "explainer": "outputs/fee_explainer.md"},
  "validation": {"passed": true, "violations": []},
  "approval": {"decision": "APPROVED|REJECTED", "at": "ISO-8601"},
  "actions": [{"name": "append_to_doc", "status": "ok|error", "detail": ""}]
}
```

### 3.10 Configuration & Secrets

- Run config via CLI args + a config file (product name, fee hints, date window, model, temperature, thresholds, output paths).
- Secrets (LLM API key, MCP/Google credentials) via environment variables or a secret manager — never committed.
- Model temperature pinned low; seed fixed where supported to maximize reproducibility.

## 4. Data Contracts

### 4.1 Reviews CSV

| Column | Required | Notes |
|---|---|---|
| `date` | Yes | Parsed to ISO date. |
| `rating` | Yes | Integer 1–5. |
| `review_text` | Yes | Free text; deduplicated, trimmed. |
| `author` | No | PII-stripped, not stored in outputs. |
| `version` | No | App version. |
| `source` | No | Store/channel. |

### 4.2 `insights.json`

As defined in PRD §4.1. This is the single source of truth consumed by generation; the LLM never recomputes counts from raw text.

```json
{
  "review_window": {"start": "", "end": "", "count": 0},
  "themes": [{"label": "", "description": "", "count": 0, "share": 0.0, "avg_rating": 0.0}],
  "top_themes": ["", "", ""],
  "quotes": [{"theme": "", "text": "", "date": "", "rating": 0}],
  "fee_issue": {"name": "", "confusion_summary": "", "mention_count": 0, "evidence_quotes": []}
}
```

### 4.3 Artifacts

- `outputs/weekly_pulse.md` — internal pulse.
- `outputs/fee_explainer.md` — support snippet with 2 links + `Last checked` date.
- `outputs/run_report.json` — optional machine-readable summary for the demo.

## 5. End-to-End Sequence

```mermaid
sequenceDiagram
    autonumber
    participant U as User/Operator
    participant O as Orchestrator
    participant I as Ingestion
    participant C as Intelligence
    participant G as Generation
    participant V as Validators
    participant A as Approval Gate
    participant M as MCP Client
    participant S as Doc/Gmail
    participant L as Audit Log

    U->>O: run(reviews.csv, config)
    O->>I: load + clean + validate
    I-->>O: cleaned reviews + window
    O->>C: cluster, top3, quotes, fee
    C-->>O: insights.json
    O->>G: generate pulse + explainer
    G-->>O: draft artifacts
    O->>V: validate limits/schema/grounding
    V-->>O: PASS | FAIL(regenerate once)
    O->>A: preview both payloads
    A-->>O: APPROVED | REJECTED
    alt APPROVED
        O->>M: append_to_doc(payload)
        O->>M: create_email_draft(payload)
        M->>S: write doc / create draft
        S-->>M: links/IDs or errors
        M-->>O: per-action results
    else REJECTED
        O->>O: stop, no write actions
    end
    O->>L: write audit record
    O-->>U: confirmation (links or fallback text)
```

## 6. Technology Choices

| Concern | Choice | Rationale |
|---|---|---|
| Language | Python 3.11 | Strong data/ML ecosystem; matches PRD repo structure. |
| Data handling | pandas | CSV cleaning, grouping, counts, shares. |
| Embeddings/clustering | Sentence-Transformers + HDBSCAN (fallback KMeans ≤5) | Unsupervised themes without fixed k; deterministic fallback. |
| LLM | Any provider supporting structured/JSON output, low temperature | Labels, classification, phrasing under schema constraints. |
| Source retrieval | HTTP fetch + HTML-to-text | Verify reachability and ground fee facts. |
| MCP actions | MCP client (Google Docs/Notion, Gmail) or Zapier/Make webhook | PRD permits any; pick one and keep interface stable. |
| Approval | CLI prompt or web modal | Must be visible and block writes. |
| Logging | JSONL local file | Simple, append-only, auditable. |
| Packaging | `pyproject.toml` + venv | Reproducible install. |

## 7. Safety, Privacy, and Security

- **Human-in-the-loop:** the MCP client is instantiated only after `APPROVED`; rejection yields zero tool calls.
- **No auto-send:** Gmail integration requests draft/compose scope only; there is no send method in the code.
- **PII minimization:** reviewer names/phones/emails/account IDs redacted before quotes are emitted; identity is not stored.
- **Public data only:** inputs are public store reviews.
- **Least privilege:** MCP connectors scoped to the specific doc target and draft creation.
- **Secret hygiene:** credentials from env/secret store; `.env` git-ignored.
- **Tone control:** explainer prompts forbid advice/promises/blame; validators can flag banned phrases.
- **Fail closed:** if official sources are unreachable, the explainer step fails rather than fabricating facts.

## 8. Error Handling and Fallbacks

| Failure | Behavior |
|---|---|
| Missing required CSV columns | Abort with clear error; no partial output. |
| Window outside 8–12 weeks | Warn and continue. |
| Empty/insufficient reviews | Abort with descriptive message. |
| No dominant fee confusion | `fee_issue = null`; pulse still generated; explainer skipped with status. |
| Validation fails | Regenerate once; second failure blocks approval. |
| Source URL unreachable | Try next curated official source; else fail explainer step. |
| MCP auth/connector failure | Save artifacts locally; show copy-ready text; log error per action. |
| Partial MCP success | Report each action independently; never hide the succeeded one. |

## 9. Deployment and Runtime

- **Execution model:** single batch run invoked by CLI (local machine or CI job); no long-running service required.
- **Performance target:** end-to-end pre-approval under ~2 minutes for ≤2,000 reviews.
- **Runtime deps:** Python env, embedding model (local cache or API), LLM API, MCP connectors/auth, outbound network for source checks.
- **Outputs:** written to `outputs/` and `logs/`; demo can be a ≤3-minute recording.

## 10. Repository Mapping

```
/data/reviews_sample.csv     # sample public reviews
/src/main.py                 # orchestrator / CLI (added for wiring)
/src/ingest.py               # load, clean, validate, PII strip
/src/cluster.py              # themes, top 3, quotes, fee detection
/src/sources.py              # fetch/verify official sources
/src/generate.py             # pulse + explainer generation
/src/validate.py             # word/bullet/schema/grounding checks
/src/approval.py             # approval gate (CLI or UI)
/src/mcp_actions.py          # append-to-doc, create-email-draft
/src/audit.py                # audit log writer
/outputs/insights.json
/outputs/weekly_pulse.md
/outputs/fee_explainer.md
/logs/audit.log
PRD.md  README.md  SOURCES.md  architecture.md
```

## 11. Testing Strategy

| Layer | Tests |
|---|---|
| Ingestion | Column validation, dedupe, date parsing, PII redaction, window warnings. |
| Intelligence | Theme count ≤5, top-3 ranking/tie-break, quote string-match to CSV, fee mention counting. |
| Generation | Pulse ≤250 words, exactly 3 actions, explainer ≤6 bullets, 2 links, fee linkage, freshness stamp. |
| Approval | Rejection → zero MCP calls; approval → exactly two calls. |
| MCP actions | Per-action success/failure isolation; no send capability present. |
| Audit | Record contains decision, actions, results, input hash. |

Use fixture CSVs (clean, duplicate-heavy, fee-confusion-heavy, no-fee-signal) and mocked MCP/LLM/source fetchers for deterministic tests.

## 12. Risks and Trade-offs

| Risk | Architectural mitigation |
|---|---|
| LLM fabricates quotes/stats | Index-selected quotes + string match; counts computed in code. |
| Generic/incorrect fee facts | Curated official sources fetched and cited; fail closed if unreachable. |
| Length overruns | Code-level validators + one regeneration pass. |
| Accidental email send | Draft-only scope; no send code path. |
| MCP outage | Local `.md` fallback + copy-ready text. |
| Weak fee signal | Explicit null result instead of forced output. |
| Clustering instability | Fixed seed/temperature; fallback KMeans; report theme counts from data. |

## 13. Open Architecture Decisions

1. **Doc target:** Google Docs vs Notion (affects MCP tool + payload mapping).
2. **Approval surface:** CLI prompt vs web modal vs Zapier/Make approval step.
3. **LLM/embedding provider:** impacts cost, latency, and structured-output reliability.
4. **Official sources:** which 2 official URLs are cited and how facts are extracted.
5. **MCP transport:** direct MCP servers vs webhook automation.
