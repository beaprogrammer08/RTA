from __future__ import annotations

from src.vercel_app import status_payload
from src.vercel_http import JsonHandler


class handler(JsonHandler):
    def do_GET(self) -> None:  # noqa: N802
        self.respond(status_payload())
