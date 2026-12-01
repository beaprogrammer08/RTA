# Review-to-Action

Weekly Product Pulse + grounded Fee Explainer demo with a human approval gate.

## What works

- Explicit-source scraping, loading, chunking, embeddings, and local vector search
- Grounded retrieval with a minimum of two official sources
- Weekly pulse generation (≤250 words, exactly 3 action ideas)
- Fee explainer generation (≤6 bullets, 2 official links, freshness date)
- Approval UI with Approve / Reject
- Simulated MCP actions: local doc entry + email draft (no send path)
- Local audit log at `logs/approval_audit.jsonl`
- Hosted Vercel demo mode with preloaded demo data

## Run locally

```bash
python3 -m src.webapp --demo --force-demo --port 8000
```

Open <http://127.0.0.1:8000/>.

Stop the server:

```bash
kill "$(cat logs/webapp.pid)"
```

CLI stages:

```bash
python3 -m src.scrape
python3 -m src.main --load --chunk --embed --store
python3 -m src.main --retrieve --generate
python3 -m src.main --generate
```

## Run tests

```bash
python3 -m unittest discover -s tests -v
```

## Deploy with GitHub + Vercel

1. Push this repository to GitHub.
2. In Vercel, choose **Add New → Project** and import the GitHub repository.
3. Keep the detected settings; `vercel.json` already sets:
   - static output: `web/`
   - Python API functions: `api/*.py`
4. Deploy.

Routes:

- `/` — dashboard
- `/api/status` — current demo status
- `/api/demo` — reload demo data
- `/api/run` — run `retrieve` or `generate`
- `/api/approve` — submit `APPROVED` or `REJECTED`
- `/api/healthz` — health check

The Vercel version is a demo deployment. It seeds the demo corpus into `/tmp` and uses simulated MCP actions; it does not write to Google Docs, Notion, or Gmail. Real connectors and real source ingestion should run in the local/self-hosted version.

## Notes

- `SOURCES.md` defines the only URLs fetched. Groww pages are supporting sources; fund-house, SEBI, and AMFI pages belong under `## Official sources`.
- The hosted demo intentionally disables scrape/load/chunk/embed/store actions.
- No secrets belong in this repository. Use environment variables for future live LLM/MCP credentials.
# milestone5
# RTA
