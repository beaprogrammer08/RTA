from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

FEEDBACK_LOG = "feedback.jsonl"


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def feedback_log_path(logs_dir: Path) -> Path:
    return logs_dir / FEEDBACK_LOG


def record_feedback_local(logs_dir: Path, payload: dict[str, Any]) -> dict[str, Any]:
    entry = {
        "at": _utc_now(),
        "source": "local",
        **payload,
    }
    logs_dir.mkdir(parents=True, exist_ok=True)
    path = feedback_log_path(logs_dir)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def submit_feedback(
    logs_dir: Path,
    message: str,
    *,
    email: str = "",
    name: str = "",
    page: str = "",
    extra: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    text = str(message or "").strip()
    if not text:
        return 2, {"error": "message is required"}
    if len(text) > 5000:
        return 2, {"error": "message too long (max 5000 characters)"}

    payload: dict[str, Any] = {
        "message": text,
        "email": str(email or "").strip()[:320],
        "name": str(name or "").strip()[:160],
        "page": str(page or "").strip()[:200],
    }
    if extra and isinstance(extra, dict):
        payload["extra"] = extra

    webhook = os.getenv("N8N_FEEDBACK_WEBHOOK_URL", "").strip()
    if webhook:
        body = json.dumps(
            {
                "type": "rta_feedback",
                "at": _utc_now(),
                **payload,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        secret = os.getenv("N8N_FEEDBACK_SECRET", "").strip()
        if secret:
            headers["x-feedback-secret"] = secret
        try:
            req = urllib.request.Request(webhook, data=body, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=15) as resp:
                status = resp.getcode()
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                detail = ""
            msg = f"n8n webhook error: HTTP {exc.code}"
            if detail:
                msg += f" - {detail}"
            return 2, {"error": msg}
        except Exception as exc:  # noqa: BLE001
            entry = {"at": _utc_now(), "source": "n8n-failed", **payload, "error": str(exc)}
            try:
                record_feedback_local(logs_dir, entry)
            except OSError:
                pass
            return 2, {"error": f"n8n webhook failed: {type(exc).__name__}: {exc}"}
        entry = {"at": _utc_now(), "source": "n8n", "webhook_status": status, **payload}
        try:
            record_feedback_local(logs_dir, entry)
        except OSError:
            pass
        return 0, {"ok": True, "source": "n8n", "entry": entry}

    try:
        entry = record_feedback_local(logs_dir, payload)
    except OSError as exc:
        return 2, {"error": f"could not save feedback: {exc}"}
    return 0, {"ok": True, "source": "local", "entry": entry}
