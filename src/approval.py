from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

VALID_DECISIONS = {"APPROVED", "REJECTED"}


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _canonical(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _payload_hash(payload: dict[str, Any]) -> str:
    return "sha256:" + hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


def _extract_bullets(markdown: str) -> list[str]:
    bullets: list[str] = []
    for line in markdown.splitlines():
        stripped = line.strip()
        if stripped.startswith("- "):
            bullets.append(stripped[2:].strip())
    return bullets


def _top_themes(insights: dict[str, Any]) -> list[str]:
    themes = insights.get("top_themes")
    if isinstance(themes, list):
        values = [str(item).strip() for item in themes if str(item).strip()]
        if values:
            return values
    rows = insights.get("themes")
    if isinstance(rows, list):
        return [
            str(row.get("label") or row.get("theme")).strip()
            for row in rows
            if isinstance(row, dict) and str(row.get("label") or row.get("theme")).strip()
        ]
    return []


@dataclass
class ApprovalPayloads:
    doc: dict[str, Any]
    email: dict[str, Any]
    payload_hash: str = ""

    def __post_init__(self) -> None:
        if not self.payload_hash:
            self.payload_hash = _payload_hash({"doc": self.doc, "email": self.email})

    def as_dict(self) -> dict[str, Any]:
        return {
            "payload_hash": self.payload_hash,
            "doc": self.doc,
            "email": self.email,
        }


def build_approval_payloads(
    insights: dict[str, Any],
    pulse_markdown: str,
    explainer_markdown: str,
    generation: dict[str, Any] | None,
    *,
    today: date | None = None,
) -> ApprovalPayloads:
    if not pulse_markdown.strip():
        raise ValueError("weekly pulse is missing")
    if not explainer_markdown.strip():
        raise ValueError("fee explainer is missing")
    if not isinstance(generation, dict) or generation.get("status") != "ok":
        raise ValueError("generation must be complete before approval")

    fee_issue = insights.get("fee_issue")
    if not isinstance(fee_issue, dict) or not str(fee_issue.get("name") or "").strip():
        raise ValueError("insights.json has no fee issue")
    fee_name = str(fee_issue["name"]).strip()

    explainer = generation.get("explainer")
    links = explainer.get("source_links") if isinstance(explainer, dict) else None
    if not isinstance(links, list):
        links = []
    source_links = [
        {
            "title": str(link.get("title") or "Official source"),
            "url": str(link.get("source_url") or link.get("url") or ""),
        }
        for link in links
        if isinstance(link, dict)
        and str(link.get("source_url") or link.get("url") or "").strip()
    ]
    if len(source_links) != 2:
        raise ValueError("fee explainer must have exactly 2 official source links")

    decision_date = today or date.today()
    generated_at = str(generation.get("generated_at") or "")
    date_value = (
        generated_at[:10]
        if len(generated_at) >= 10 and generated_at[4] == "-"
        else decision_date.isoformat()
    )

    doc_payload = {
        "date": date_value,
        "top_themes": _top_themes(insights),
        "weekly_pulse": pulse_markdown.strip(),
        "identified_fee_issue": fee_name,
        "explanation_bullets": _extract_bullets(explainer_markdown),
        "source_links": source_links,
    }
    email_payload = {
        "draft_only": True,
        "subject": f"Weekly Product Pulse + Customer Clarification — {date_value}",
        "body": pulse_markdown.strip() + "\n\n---\n\n" + explainer_markdown.strip(),
        "source_links": source_links,
    }
    return ApprovalPayloads(doc=doc_payload, email=email_payload)


@dataclass
class ApprovalDecision:
    decision: str
    at: str
    payload_hash: str
    actions: list[dict[str, Any]] = field(default_factory=list)
    approver: str = "local-user"

    def as_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "at": self.at,
            "payload_hash": self.payload_hash,
            "actions": self.actions,
            "approver": self.approver,
        }


def normalize_decision(value: Any) -> str:
    decision = str(value or "").strip().upper()
    if decision not in VALID_DECISIONS:
        raise ValueError("decision must be APPROVED or REJECTED")
    return decision


def record_decision(
    log_path: Path,
    decision: str,
    payload_hash: str,
    actions: list[dict[str, Any]] | None = None,
    *,
    approver: str = "local-user",
) -> dict[str, Any]:
    normalized = normalize_decision(decision)
    entry = ApprovalDecision(
        decision=normalized,
        at=_utc_now(),
        payload_hash=payload_hash,
        actions=list(actions or []),
        approver=approver,
    ).as_dict()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def read_decisions(log_path: Path) -> list[dict[str, Any]]:
    if not log_path.exists():
        return []
    decisions: list[dict[str, Any]] = []
    try:
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            payload = json.loads(line)
            if isinstance(payload, dict):
                decisions.append(payload)
    except (OSError, json.JSONDecodeError):
        return decisions
    return decisions


def read_last_decision(log_path: Path) -> dict[str, Any] | None:
    decisions = read_decisions(log_path)
    return decisions[-1] if decisions else None
