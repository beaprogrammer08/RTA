from __future__ import annotations

from datetime import datetime, timezone

from src.vercel_http import JsonHandler


class handler(JsonHandler):
    def do_GET(self) -> None:  # noqa: N802
        self.respond(
            {
                "status": "ok",
                "hosted": True,
                "time": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            }
        )
