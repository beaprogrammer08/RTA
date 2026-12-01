from __future__ import annotations

from src.vercel_app import demo_payload
from src.vercel_http import JsonHandler


class handler(JsonHandler):
    def do_POST(self) -> None:  # noqa: N802
        self.respond({"ok": True, "stage": "demo", "status": demo_payload()})
