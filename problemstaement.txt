# PRD: Review-to-Action Workflow (Weekly Product Pulse + Fee Explainer)

| | |
|---|---|
| **Document owner** | _[Your name]_ |
| **Status** | Draft v1.0 |
| **Milestone** | 5 (builds on Milestone 4 product) |
| **Product under analysis** | _[Milestone 4 product, e.g. Groww / Zerodha Coin / INDmoney]_ <br>_Assumption: a mutual-fund / investing app, where "exit load" is the example fee. Swap in your product and its fee._ |

---

## 1. Overview

### 1.1 Problem
Public app reviews contain strong signals about product issues and recurring customer confusion, but they are unstructured and rarely reach Product and Support in a usable form. Product teams lack a weekly view of sentiment. Support teams answer the same "why was I charged?" question repeatedly with inconsistent wording.

### 1.2 Solution
An AI workflow that:
1. Ingests 8–12 weeks of public reviews (CSV).
2. Clusters them into ≤5 themes and surfaces the top 3.
3. Detects one frequently misunderstood fee/charge.
4. Generates a **Weekly Product Pulse** (internal, ≤250 words) and a **Fee Explainer** (customer-facing support snippet, ≤6 bullets, 2 official sources).
5. After **explicit human approval**, uses MCP to append the output to a Notes/Doc and create an **email draft** (never auto-sent).

### 1.3 Goals
- Convert raw reviews into a structured, repeatable weekly artifact.
- Link the fee explainer directly to confusion evidenced in reviews (not a generic topic).
- Demonstrate safe tool use: no write action runs without approval.

### 1.4 Non-Goals
- Real-time review monitoring or scraping at scale.
- Auto-sending email or posting to customers.
- Sentiment dashboards, multi-product support, or multilingual analysis.
- Giving financial or legal advice. The explainer states facts from official sources only.

---

## 2. Users and Use Cases

| Persona | Need | How the workflow helps |
|---|---|---|
| **Product Manager** | Weekly view of sentiment, themes, and trends | Pulse note with themes, quotes, key observation, 3 actions |
| **Support Lead** | Consistent, accurate explanation for recurring confusion | Reusable fee-explainer snippet with official links |
| **Reviewer / Approver** (PM or Support Lead) | Control over what gets logged and shared | Approval gate before any MCP action |

**Primary scenario:** Reviews repeatedly say "I was charged exit load unexpectedly." The system tags theme *Pricing confusion*, flags *Exit load misunderstanding*, writes the pulse and the explainer, and, once approved, logs both to a doc and drafts an email.

---

## 3. Scope

### In scope
- One reviews CSV input (public reviews, last 8–12 weeks).
- Theme clustering, quote extraction, fee-confusion detection.
- Two generated outputs (Pulse, Explainer) under strict length and tone constraints.
- Approval gate plus two MCP actions (append to doc, create email draft).
- README, sample data, source list, demo.

### Out of scope
- Live scraping pipelines, authentication flows beyond MCP connector setup, analytics UI beyond a simple demo screen.

---

## 4. Functional Requirements

### 4.1 Step 1: Review Intelligence Layer

| ID | Requirement | Acceptance criteria |
|---|---|---|
| FR-1.1 | Load a reviews CSV | Accepts columns: `date`, `rating`, `review_text` (optional: `author`, `version`, `source`). Rejects/flags missing required columns. |
| FR-1.2 | Validate time window | Reviews span 8–12 weeks; warn if outside range. |
| FR-1.3 | Clean data | Drop empty/duplicate reviews; trim; normalize dates. **PII is stripped** from quotes (names, phone, email, account IDs). |
| FR-1.4 | Cluster into themes | **Max 5 themes**, each with a label, one-line description, review count, share of total, avg rating. |
| FR-1.5 | Rank top themes | **Top 3** themes by volume (tie-break: lower avg rating). |
| FR-1.6 | Extract quotes | **3 real quotes** verbatim from the CSV, one per top theme, each ≤ 30 words, with date and rating. No fabricated or edited text. |
| FR-1.7 | Detect fee confusion | Identify **1** recurring fee/charge misunderstanding, supported by: mention count, 2+ supporting quotes (may overlap with FR-1.6), and a one-line description of the confusion. |

**Output schema (`insights.json`):**
```json
{
  "review_window": {"start": "", "end": "", "count": 0},
  "themes": [{"label": "", "description": "", "count": 0, "share": 0.0, "avg_rating": 0.0}],
  "top_themes": ["", "", ""],
  "quotes": [{"theme": "", "text": "", "date": "", "rating": 0}],
  "fee_issue": {"name": "", "confusion_summary": "", "mention_count": 0, "evidence_quotes": []}
}
```

### 4.2 Step 2: Weekly Product Pulse (Internal)

| ID | Requirement | Acceptance criteria |
|---|---|---|
| FR-2.1 | Generate structured note | **≤250 words** total. Sections: **Top themes**, **Supporting quotes**, **Key observation**, **3 action ideas**. |
| FR-2.2 | Ground in data | Every theme, number, and quote traces to `insights.json`. No invented stats. |
| FR-2.3 | Actionable | Exactly 3 action ideas, each specific and owner-assignable (e.g., "Show exit-load % and window on the redemption confirmation screen"). |
| FR-2.4 | Word-count check | Automated check; regenerate once if >250 words. |

### 4.3 Step 3: Fee Explainer (Customer Support Snippet)

| ID | Requirement | Acceptance criteria |
|---|---|---|
| FR-3.1 | Derive from Step 1 | Fee explained **must equal** `fee_issue.name` from insights. |
| FR-3.2 | Format | **≤6 bullets**, plain language, neutral, facts-only tone. No promises, advice, or blame. |
| FR-3.3 | Sources | **2 official source links** (regulator, fund house, or the product's own help page). Links must be reachable at generation time. |
| FR-3.4 | Freshness stamp | Ends with `Last checked: <YYYY-MM-DD>`. |
| FR-3.5 | Reusable | Written so Support can paste it into macros/replies unchanged. |

**Example (for exit load):**
- Exit load is a fee some mutual fund schemes charge when units are redeemed within a set period after purchase.
- The percentage and holding period differ by scheme and are stated in the scheme's official documents.
- It is deducted from the redemption amount, not charged separately.
- Units held beyond the exit-load period are generally not subject to it.
- Check the scheme's details before redeeming.
- _Sources:_ [link 1], [link 2] · _Last checked: YYYY-MM-DD_

### 4.4 Step 4: MCP Actions (Approval-Gated)

| ID | Requirement | Acceptance criteria |
|---|---|---|
| FR-4.1 | **Approval gate** | Before any MCP call, show a preview of both payloads (doc entry and email draft) with **Approve** / **Reject** (or typed `APPROVE`). |
| FR-4.2 | No action without approval | Rejection or no response means zero tool calls. Logged as "rejected". |
| FR-4.3 | Action 1: Append to Notes/Doc | Appends this payload to Google Docs or Notion: `{date, top_themes, weekly_pulse, identified_fee_issue, explanation_bullets, source_links}` |
| FR-4.4 | Action 2: Create email draft | Gmail draft only. **Subject:** `Weekly Product Pulse + Customer Clarification — <date>`. **Body:** weekly pulse, then the fee explanation as a reusable support snippet. **Never auto-send.** |
| FR-4.5 | Confirmation and errors | Show success (doc link, draft link) or a clear failure message per action; one action failing does not silently hide the other. |
| FR-4.6 | Audit trail | Write a local log: timestamp, approver decision, actions run, results. |

**Implementation options (any one):** Zapier/Make scenario via webhook; LLM function calling with MCP tools; or a simulated approval step (button/input prompt) wired to real doc/email APIs. **Minimum bar:** visible approval step, then both actions execute.

---

## 5. Workflow

```
Reviews CSV
   │
   ▼
[1] Clean & validate ──► [2] Cluster (≤5 themes) ──► [3] Top 3 + 3 quotes + fee issue
                                                              │
                          ┌───────────────────────────────────┤
                          ▼                                   ▼
               [4] Weekly Pulse (≤250 words)       [5] Fee Explainer (≤6 bullets, 2 links, date)
                          └───────────────┬───────────────────┘
                                          ▼
                              [6] APPROVAL GATE (human)
                                  │ Approve          │ Reject
                                  ▼                  ▼
                    [7a] Append to Doc        Stop, log "rejected"
                    [7b] Create Gmail draft
                                  ▼
                       [8] Confirmation + audit log
```

---

## 6. Non-Functional Requirements

| Area | Requirement |
|---|---|
| **Accuracy** | Quotes are verbatim; themes and counts reproducible from the CSV; fee facts match the cited sources. |
| **Safety** | No auto-send; no write action without approval; PII removed from outputs. |
| **Tone** | Pulse: concise, analytical. Explainer: neutral, factual, no advice. |
| **Determinism** | Low temperature for generation; fixed schema; word/bullet limits enforced by code, not only by prompt. |
| **Performance** | End-to-end run (pre-approval) in under ~2 minutes for ≤2,000 reviews. |
| **Privacy** | Only public reviews used; no storage of reviewer identity. |
| **Observability** | Each run logs inputs hash, outputs, and approval decision. |

---

## 7. Data and Sources

### 7.1 Reviews CSV
- Source: public store reviews (Google Play / App Store) for the selected product, last 8–12 weeks.
- Sample file committed to repo as `data/reviews_sample.csv`.

### 7.2 Source list (4–6 URLs)
Compile in `SOURCES.md`, e.g.:
1. Official regulator page on the fee (e.g., SEBI/AMFI for exit load)
2. Fund house / product help-centre article on the fee
3. Product's fee/charges page
4. Public review page(s) used for the CSV
5. _(Optional)_ Regulator FAQ or circular
6. _(Optional)_ MCP / tool documentation

Two of these (official) are used as the explainer's cited links.

---

## 8. Success Metrics

| Metric | Target |
|---|---|
| Themes produced | ≤5, top 3 identified |
| Quotes | 3, verbatim, traceable to CSV rows |
| Pulse length | ≤250 words, 100% of runs |
| Explainer | ≤6 bullets, 2 working official links, "Last checked" present |
| Fee linkage | Explainer fee = fee detected in reviews |
| Approval gating | 0 tool calls pre-approval; 2 tool calls post-approval |
| Demo | ≤3 minutes, end to end |

---

## 9. Risks and Mitigations

| Risk | Mitigation |
|---|---|
| LLM fabricates quotes or stats | Quotes selected by index from the CSV and string-matched; numbers computed in code. |
| Generic or incorrect fee facts | Retrieve from official URLs; cite them; add "Last checked". |
| Exceeding length limits | Programmatic validation plus one regeneration pass. |
| Accidental email send | Use "create draft" only; no send scope requested. |
| MCP connector/auth failure | Fallback: save outputs as `.md` locally and show copy-ready text. |
| Weak fee signal in data | If no fee has meaningful mentions, report "no dominant fee confusion" instead of forcing one. |

---

## 10. Deliverables Checklist

- [ ] Working prototype link **or** ≤3-min demo video
- [ ] `weekly_pulse.md` (MD/PDF/Doc)
- [ ] Notes/Doc screenshot or text showing the appended entry
- [ ] Email draft screenshot/text
- [ ] `data/reviews_sample.csv`
- [ ] `SOURCES.md` (4–6 URLs)
- [ ] `README.md` containing:
  - [ ] How to run
  - [ ] Where MCP approval happens
  - [ ] What fee issue was identified from reviews

---

## 11. Suggested Repo Structure

```
/data/reviews_sample.csv
/src/ingest.py         # load, clean, validate
/src/cluster.py        # themes, top 3, quotes, fee detection
/src/generate.py       # pulse + explainer, with length checks
/src/approval.py       # approval gate (UI button or CLI prompt)
/src/mcp_actions.py    # append-to-doc, create-email-draft
/outputs/insights.json
/outputs/weekly_pulse.md
/outputs/fee_explainer.md
/logs/audit.log
PRD.md  README.md  SOURCES.md
```

---

## 12. Milestones

| Phase | Deliverable |
|---|---|
| 1 | Collect and clean reviews CSV; define schema |
| 2 | Clustering, top themes, quotes, fee detection |
| 3 | Pulse and explainer generation with validators |
| 4 | Approval gate and MCP actions (doc + draft) |
| 5 | Demo recording, README, sources, sample outputs |

---

## 13. Open Questions
1. Which product and fee from Milestone 4 should be finalized? (Currently assumed: investing app / exit load.)
2. Doc target: Google Docs or Notion?
3. Approval UI: web button, CLI prompt, or Zapier/Make step?
4. Which official sources will be cited for the explainer?
