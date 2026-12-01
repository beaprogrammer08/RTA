from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class ActionResult:
    ok: bool
    detail: str = ""
    link: str = ""


class MCPClient(Protocol):
    def append_to_doc(self, payload: dict[str, Any]) -> ActionResult:
        ...

    def create_email_draft(self, payload: dict[str, Any]) -> ActionResult:
        ...


class UnimplementedMCPClient:
    def append_to_doc(self, payload: dict[str, Any]) -> ActionResult:
        raise NotImplementedError("MCP doc append is implemented in Phase 4")

    def create_email_draft(self, payload: dict[str, Any]) -> ActionResult:
        raise NotImplementedError("MCP email draft is implemented in Phase 4")
