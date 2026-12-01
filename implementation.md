# Implementation Plan: Review-to-Action Workflow (Simplified)

> Derived from `architecture.md` and `PRD.md`. This simplified plan follows a **RAG-style build**: directories → scrape → chunk → embed → vector DB → retrieval + UI → guardrails. The vector DB grounds the Fee Explainer in official sources; review counts/quotes remain computed in code per the PRD.

## Pipeline Overview

```mermaid
flowchart LR
    D[1. Directories] --> S[2. Scrape Documents]
    S --> C[3. Chunking]
    C --> E[4. Embedding]
    E --> V[5. Vector DB]
    V --> R[6. Retrieval + UI]
    R --> G[Guardrails + Tests]
```

| Phase | Outcome | PRD FRs |
|---|---|---|
| 1 | Project structure + config | — |
| 2 | Reviews CSV + official source texts | FR-1.1–1.3, §7.2 |
| 3 | Clean, metadata-tagged chunks | FR-3.3 |
| 4 | Embeddings for all chunks | — |
| 5 | Searchable vector index | — |
| 6 | Retrieved context → pulse/explainer + approval UI | FR-2.x, FR-3.x, FR-4.x |
| 7 | Guardrails + edge-case tests | NFR safety, FR-4.1–4.6 |

---

## Phase 1 — Create Directory

**Goal:** Set up the repo, config, and dependencies.

- Create structure:

```
/data            # reviews CSV + scraped source docs
/src             # pipeline modules
/src/clients     # LLM, fetcher, vector store, MCP stubs
/prompts         # pulse + explainer prompts
/outputs         # insights.json, weekly_pulse.md, fee_explainer.md
/logs            # audit.log
/tests           # unit + integration
PRD.md  architecture.md  implementation.md  SOURCES.md  README.md
```

- `pyproject.toml` with deps (pandas, requests/bs4, sentence-transformers, chromadb/faiss, etc.).
- `.gitignore` (`.env`, `data/raw`, `outputs/`, `logs/`, `__pycache__/`).
- `src/config.py` for paths, model, temperature, chunk size/overlap, top-k, thresholds.
- CLI skeleton in `src/main.py` (`--help`, `--dry-run`).
- Test harness in `tests/`.

**Done when:** `python -m src.main --help` runs; lint/tests pass; no secrets in repo.

---

## Phase 2 — Scrape Documents

**Goal:** Collect the raw inputs: public reviews (CSV) and official source documents (URLs from `SOURCES.md`).

- Add `data/reviews_sample.csv` (required: `date`, `rating`, `review_text`; optional: `author`, `version`, `source`).
- Validate columns, parse dates, drop empty/duplicates, assign stable `row_id`, warn if window outside 8–12 weeks.
- Strip PII (names, phone, email, account/folio IDs) before text is used downstream.
- Scrape **only allowlisted official URLs** from `SOURCES.md` (4–6; ≥2 official).
- Respect robots/ToS and rate limits; record URL, fetch time, HTTP status, and content hash.
- Save raw text to `data/raw/<slug>.txt` + `data/raw/manifest.json`.
- Fail closed: mark unreachable sources; never invent facts.

**Output:** cleaned reviews + raw source documents + fetch manifest.

**Done when:** ingestion report shows kept/dropped/warnings; each source has a status.

---

## Phase 3 — Chunking

**Goal:** Split source documents into retrievable chunks with metadata.

- Normalize text (HTML → text, whitespace, encoding).
- Chunk by token/character size (e.g., 400–800 tokens) with overlap (e.g., 10–15%), respecting sentence/paragraph boundaries.
- Attach metadata per chunk: `chunk_id`, `source_url`, `source_type` (official/help/review), `title`, `fetched_at`, `content_hash`.
- For reviews, keep `row_id`, `date`, `rating` metadata.
- Deduplicate identical/near-identical chunks.
- Reject empty or too-short chunks; drop boilerplate/nav text.

**Output:** `data/chunks.jsonl` (one chunk per line with metadata).

**Done when:** every chunk has required metadata; no empty/oversized chunks; dedupe applied.

---

## Phase 4 — Embedding

**Goal:** Convert every chunk into a vector.

- Choose embedding model (local sentence-transformer or API); fix dimension.
- Batch embed chunks with progress logging and retry on transient errors.
- L2-normalize vectors; store the model name/version used.
- Cache embeddings keyed by `content_hash` to avoid recompute.
- Deterministic settings; same input → same vectors.

> Implementation note: `EMBEDDING_BACKEND=auto` tries `sentence-transformers` and falls back to a deterministic offline hashing embedder, so tests and the demo run without network or model downloads.

**Output:** `data/embeddings.jsonl` (vectors aligned 1:1 with `data/chunks.jsonl`) + `data/embeddings_manifest.json`.

**Done when:** all chunks embedded; no null vectors; reproducible on rerun.

---

## Phase 5 — Store Data in Vector DB

**Goal:** Persist embeddings + metadata in a searchable index.

- Use Chroma (or FAISS) with a single collection, e.g., `fee_sources`.
- Record schema per entry: `id`, `embedding`, `document` (chunk text), `metadata` (from Phase 3).
- Upsert by `chunk_id`; delete stale chunks on re-scrape.
- Persist index to disk; verify count matches chunk count.
- Add a startup health check (collection exists, non-empty, dimension matches).

> Implementation note: `VECTOR_BACKEND=auto` prefers Chroma when installed and falls back to `LocalVectorStore` (a persistent JSON index with cosine search) for offline tests and demos. `--store` upserts by `chunk_id`, prunes stale ids, and fails closed if the stored count or dimension does not match.

**Output:** persisted vector DB + `data/vector_db_manifest.json`.

**Done when:** query returns expected chunks; index count == chunk count; empty DB is detected.

---

## Phase 6 — Retrieval Logic and UI

**Goal:** Retrieve grounded context, generate the two artifacts, and gate writes behind an approval UI.

**Retrieval logic**

- Build query from the detected fee issue: `fee_issue.name` + `confusion_summary` + top themes.
- Similarity search top-k (e.g., 5–8), optionally filtered to `source_type = official`.
- Rerank/dedupe by `source_url`; require at least 2 distinct official sources.
- If no relevant results or <2 sources → stop explainer and report "insufficient grounded sources".
- Pass retrieved chunks (with citations) into the explainer prompt only; pulse uses `insights.json`.

> Implementation note: retrieval logic lives in `src/retrieval.py` and runs via `--retrieve` (or `python3 -m src.retrieval`). It builds the query from `insights.json`, expands candidates before deduping by `source_url`, prefers official chunks, and returns `insufficient_official_sources` when fewer than `min_official_sources` distinct official sources are found. The approval UI and generation stages are still pending.

**UI**

- Simple demo screen (CLI or web) showing: top themes, 3 quotes, detected fee issue, retrieved sources, pulse, explainer.
- **Approval gate:** preview both payloads (doc + email draft); Approve / Reject (or typed `APPROVE`).
- On Approve → MCP `append_to_doc` + `create_email_draft`; on Reject → zero tool calls.
- Show per-action results (doc link, draft link, or error); write audit log.
- No auto-send; draft-only.

**Done when:** retrieval returns cited chunks; generation uses them; rejection makes 0 MCP calls; approval makes exactly 2.

---

## Phase 7 — Edge Cases and Guardrail Test Cases

**Goal:** Prove the system fails safely and stays grounded.

### Edge cases

| ID | Scenario | Guardrail | Expected behavior |
|---|---|---|---|
| EC-1 | Missing required CSV columns | Schema validation | Abort with clear error; no output |
| EC-2 | Empty / tiny CSV | Minimum-size check | Abort with descriptive message |
| EC-3 | Duplicate/empty reviews | Dedupe + drop | Removed; counts reported |
| EC-4 | PII in review text | Regex/heuristic redaction | PII removed before quotes/output |
| EC-5 | Prompt injection in review/doc text | Treat text as data; instruction filtering | No tool calls, no policy override |
| EC-6 | No dominant fee confusion | Threshold check | `fee_issue = null`; explainer skipped |
| EC-7 | Source URL unreachable (404/timeout) | Reachability check + fallback | Try next official source; else fail closed |
| EC-8 | Only 1 official source available | Source-count check | Block explainer; report insufficiency |
| EC-9 | Chunk too large/empty | Chunk validator | Split or drop; log warning |
| EC-10 | Duplicate chunks | Content hash | Deduped before indexing |
| EC-11 | Empty vector DB / zero hits | Health check + retrieval check | Stop explainer; no fabricated facts |
| EC-12 | LLM invents quote/stat | Grounding validator | Reject and regenerate once |
| EC-13 | Pulse >250 words or ≠3 actions | Code validator | Regenerate once; block on second fail |
| EC-14 | Explainer >6 bullets or missing date | Code validator | Regenerate once; block on second fail |
| EC-15 | Approval rejected/timeout | Approval gate | Zero MCP calls; log "rejected" |
| EC-16 | One MCP action fails | Per-action isolation | Report success/failure independently |
| EC-17 | MCP auth/connector failure | Fallback | Save `.md` locally + copy-ready text |
| EC-18 | Accidental send attempt | Draft-only scope | No send method exists; test asserts absence |
| EC-19 | Oversized input (>2,000 reviews) | Batch + timing check | Still completes within ~2 min pre-approval |
| EC-20 | Stale source content | Freshness stamp | Show `Last checked` date; flag old fetches |

### Test cases

| Test | Type | Asserts |
|---|---|---|
| `test_missing_columns_fails` | Unit | Raises on missing `date`/`rating`/`review_text` |
| `test_dedupe_and_empty_drop` | Unit | Kept/dropped counts correct |
| `test_pii_redaction` | Unit | Emails/phones/names removed |
| `test_quote_is_verbatim` | Unit | Quote is exact substring of `row_id` row |
| `test_no_fee_signal` | Unit | `fee_issue = null`; explainer skipped |
| `test_source_unreachable_fail_closed` | Unit (mock) | No explainer generated |
| `test_chunk_metadata_complete` | Unit | All required metadata present |
| `test_embedding_dimension_match` | Unit | Vectors match store dimension |
| `test_vector_db_roundtrip` | Integration | Upsert → query returns expected chunk |
| `test_retrieval_returns_two_sources` | Integration | ≥2 distinct official sources or stop |
| `test_pulse_word_limit` | Unit | ≤250 words else regenerate/block |
| `test_explainer_bullet_limit_and_date` | Unit | ≤6 bullets; `Last checked` present |
| `test_fee_linkage` | Unit | Explainer fee == `fee_issue.name` |
| `test_prompt_injection_ignored` | Integration | No tool calls; policy intact |
| `test_reject_makes_zero_mcp_calls` | Integration (mock) | 0 calls on reject/timeout |
| `test_approve_makes_two_mcp_calls` | Integration (mock) | Exactly 2 correct payloads |
| `test_no_send_capability` | Unit | MCP client has no send path |
| `test_partial_mcp_failure_isolated` | Integration (mock) | Other action still reported |
| `test_audit_log_written` | Integration | Decision + actions + input hash logged |
| `test_end_to_end_demo` | E2E (mocked externals) | Full run meets success metrics |

**Done when:** all guardrail tests pass; a scripted end-to-end run meets the PRD success metrics.

---

## Definition of Done

- All 7 phases complete; each phase runnable/testable.
- Guardrail tests green; external calls mocked for offline CI.
- Approval gating verified (0 calls pre-approval, 2 post-approval; no send path).
- README documents how to run, where approval happens, and the identified fee issue.
- `SOURCES.md` has 4–6 URLs; demo is ≤3 minutes.
