from __future__ import annotations

from http import HTTPStatus

from src.vercel_app import approve_payload
from src.vercel_http import JsonHandler


class handler(JsonHandler):
    def do_POST(self) -> None:  # noqa: N802
        try:
            body = self.read_json()
        except (ValueError, UnicodeDecodeError):
            self.respond({"error": "invalid JSON body"}, HTTPStatus.BAD_REQUEST)
            return
        code, payload = approve_payload(body.get("decision"))
        response = {"ok": code == 0, "code": code, **payload}
        self.respond(
            response,
            HTTPStatus.OK if code == 0 else HTTPStatus.BAD_REQUEST,
        )
