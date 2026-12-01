from __future__ import annotations

import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any

from .config import PROJECT_ROOT, AppConfig, load_config
from .webapp import build_status, run_stage, seed_demo
from .workflow import submit_approval

_LOCK = threading.Lock()
_CONFIG: AppConfig | None = None
HOSTED_STAGES = {"demo", "retrieve", "generate"}


def _make_config() -> AppConfig:
    root = Path(tempfile.mkdtemp(prefix="review-to-action-vercel-"))
    sources = PROJECT_ROOT / "SOURCES.md"
    if sources.exists():
        shutil.copyfile(sources, root / "SOURCES.md")
    config = load_config(root=root)
    config.ensure_directories()
    seed_demo(config, force=True)
    return config


def get_config() -> AppConfig:
    global _CONFIG
    with _LOCK:
        if _CONFIG is None:
            _CONFIG = _make_config()
        return _CONFIG


def _hosted_status(status: dict[str, Any]) -> dict[str, Any]:
    app = status.setdefault("app", {})
    app["hosted"] = True
    app["vercel"] = True
    for stage in status.get("stages", []):
        if stage.get("id") in {"scrape", "load", "chunk"}:
            stage["done"] = True
            stage["detail"] = "Hosted demo corpus"
    return status


def status_payload() -> dict[str, Any]:
    return _hosted_status(build_status(get_config()))


def demo_payload() -> dict[str, Any]:
    config = get_config()
    summary = seed_demo(config, force=True)
    payload = _hosted_status(build_status(config))
    payload["demo_summary"] = {
        "status": summary.get("status"),
        "steps": summary.get("steps", []),
    }
    return payload


def run_payload(stage: str) -> tuple[int, dict[str, Any]]:
    normalized = str(stage or "").strip()
    if normalized not in HOSTED_STAGES:
        return 2, {
            "error": (
                "Hosted demo supports only demo, retrieve, and generate. "
                "Run scrape/load/chunk/embed/store locally for custom sources."
            )
        }

    config = get_config()
    if normalized == "demo":
        summary = seed_demo(config, force=True)
        return 0, {"summary": summary, "status": status_payload()}

    code, summary = run_stage(config, normalized)
    return code, {"summary": summary, "status": status_payload()}


def approve_payload(decision: Any) -> tuple[int, dict[str, Any]]:
    config = get_config()
    code, summary = submit_approval(config, decision)
    return code, {"summary": summary, "status": status_payload()}
