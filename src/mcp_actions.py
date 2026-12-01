from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .clients.mcp import ActionResult


def _safe_slug(value: str, fallback: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-")
    return slug[:60] or fallback


class LocalMCPClient:
    """Simulated MCP connector that writes inspectable local artifacts.

    It deliberately has no send method: the email action is draft-only.
    """

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir

    def append_to_doc(self, payload: dict[str, Any]) -> ActionResult:
        try:
            date_value = str(payload.get("date") or "undated")
            path = self.output_dir / f"mcp_doc_entry_{_safe_slug(date_value, 'draft')}.md"
            lines = [
                f"# Doc entry — {date_value}",
                "",
                "## Top themes",
            ]
            for theme in payload.get("top_themes") or []:
                lines.append(f"- {theme}")
            lines.extend(
                [
                    "",
                    "## Identified fee issue",
                    str(payload.get("identified_fee_issue") or ""),
                    "",
                    "## Weekly pulse",
                    str(payload.get("weekly_pulse") or "").strip(),
                    "",
                    "## Explanation bullets",
                ]
            )
            for bullet in payload.get("explanation_bullets") or []:
                lines.append(f"- {bullet}")
            lines.extend(["", "## Source links"])
            for link in payload.get("source_links") or []:
                title = str(link.get("title") or "Official source")
                url = str(link.get("url") or link.get("source_url") or "")
                lines.append(f"- [{title}]({url})")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
            return ActionResult(ok=True, detail="Doc entry saved locally", link=str(path))
        except OSError as exc:
            return ActionResult(ok=False, detail=f"could not save doc entry: {exc}")

    def create_email_draft(self, payload: dict[str, Any]) -> ActionResult:
        try:
            subject = str(payload.get("subject") or "Weekly Product Pulse")
            path = self.output_dir / f"mcp_email_draft_{_safe_slug(subject, 'draft')}.md"
            text = "\n".join(
                [
                    "# Gmail draft (not sent)",
                    "",
                    f"**Subject:** {subject}",
                    "**Status:** DRAFT ONLY — this client has no send path",
                    "",
                    "---",
                    "",
                    str(payload.get("body") or "").strip(),
                    "",
                ]
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            return ActionResult(
                ok=True,
                detail="Email draft saved locally; nothing was sent",
                link=str(path),
            )
        except OSError as exc:
            return ActionResult(ok=False, detail=f"could not save email draft: {exc}")


def run_mcp_actions(
    output_dir: Path,
    payloads: dict[str, Any],
) -> list[dict[str, Any]]:
    client = LocalMCPClient(output_dir)
    actions = [
        ("append_to_doc", payloads.get("doc") or {}),
        ("create_email_draft", payloads.get("email") or {}),
    ]
    results: list[dict[str, Any]] = []
    for name, payload in actions:
        try:
            if name == "append_to_doc":
                result = client.append_to_doc(payload)
            else:
                result = client.create_email_draft(payload)
            results.append({"name": name, **result.__dict__})
        except Exception as exc:  # noqa: BLE001 - isolate each action
            results.append(
                {
                    "name": name,
                    "ok": False,
                    "detail": f"{type(exc).__name__}: {exc}",
                    "link": "",
                }
            )
    return results
