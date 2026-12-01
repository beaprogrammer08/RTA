from __future__ import annotations

from http import HTTPStatus

from src.config import load_config
from src.feedback import submit_feedback
from src.vercel_http import JsonHandler


class handler(JsonHandler):
    def do_POST(self) -> None:  # noqa: N802
        try:
            body = self.read_json()
        except (ValueError, UnicodeDecodeError):
            self.respond({"error": "invalid JSON body"}, HTTPStatus.BAD_REQUEST)
            return
        config = load_config()
        config.ensure_directories()
        code, payload = submit_feedback(
            config.paths.logs,
            str(body.get("message") or ""),
            email=str(body.get("email") or ""),
            name=str(body.get("name") or ""),
            page=str(body.get("page") or ""),
        )
        self.respond(payload, HTTPStatus.OK if code == 0 else HTTPStatus.BAD_REQUEST)
