from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .approval import (
    build_approval_payloads,
    normalize_decision,
    read_last_decision,
    record_decision,
)
from .config import AppConfig
from .mcp_actions import run_mcp_actions

APPROVAL_AUDIT_FILE = "approval_audit.jsonl"


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _read_text(path: Path) -> str:
    if not path.exists():
        return ""
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


def approval_audit_path(config: AppConfig) -> Path:
    return config.paths.logs / APPROVAL_AUDIT_FILE


def approval_state(config: AppConfig) -> dict[str, Any]:
    outputs = config.paths.outputs
    insights = _read_json(outputs / "insights.json")
    generation = _read_json(outputs / "generation_manifest.json")
    pulse = _read_text(outputs / "weekly_pulse.md")
    explainer = _read_text(outputs / "fee_explainer.md")
    audit_path = approval_audit_path(config)
    last_decision = read_last_decision(audit_path)

    base: dict[str, Any] = {
        "available": False,
        "reason": "",
        "payloads": None,
        "last_decision": last_decision,
        "audit_path": str(audit_path),
        "stale": False,
    }

    if not insights:
        base["reason"] = "outputs/insights.json is missing or invalid"
        return base
    if not generation or generation.get("status") != "ok":
        base["reason"] = "pulse and explainer must be generated and valid first"
        return base
    if not pulse or not explainer:
        base["reason"] = "weekly pulse or fee explainer markdown is missing"
        return base

    try:
        payloads = build_approval_payloads(insights, pulse, explainer, generation)
    except ValueError as exc:
        base["reason"] = str(exc)
        return base

    base.update(
        {
            "available": True,
            "payloads": payloads.as_dict(),
            "stale": bool(
                last_decision
                and last_decision.get("payload_hash") != payloads.payload_hash
            ),
        }
    )
    return base


def submit_approval(
    config: AppConfig,
    decision: Any,
) -> tuple[int, dict[str, Any]]:
    try:
        normalized = normalize_decision(decision)
    except ValueError as exc:
        return 2, {"error": str(exc)}

    state = approval_state(config)
    if not state.get("available"):
        return 2, {"error": state.get("reason") or "approval is not available"}

    payloads = state["payloads"]
    payload_hash = str(payloads["payload_hash"])
    actions: list[dict[str, Any]] = []
    if normalized == "APPROVED":
        actions = run_mcp_actions(
            config.paths.outputs,
            {"doc": payloads["doc"], "email": payloads["email"]},
        )

    try:
        entry = record_decision(
            approval_audit_path(config),
            normalized,
            payload_hash,
            actions,
        )
    except OSError as exc:
        return 2, {"error": f"could not write approval audit log: {exc}"}

    return 0, {
        "decision": entry,
        "actions": actions,
        "payload_hash": payload_hash,
        "state": approval_state(config),
    }
