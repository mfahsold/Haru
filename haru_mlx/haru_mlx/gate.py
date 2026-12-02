"""Fluxibri gate client for the voice server: a session, not a request.

The gate's contract (fluxibri_core/docs/decisions.md, 2026-11-30): a voice
conversation asks for a grant, renews at turn boundaries, and dies with a
spoken goodbye when the plant says no. The goodbyes are spoken because a
dead microphone is a lie about why the conversation ended.

Everything here is advisory on one axis only: if ``GATE_URL`` is unset the
harness runs standalone (development), which is the whole point of putting
the gate in front rather than inside.

    GATE_URL=http://127.0.0.1:8090
    GATE_MODEL=voice:chain         (the gate's VOICE_ALIAS; legacy name:
                                    HARU_GATE_MODEL — the voice path is a
                                    chain of workers since 2026-12-01, the
                                    alias names a session, not a model)

Only the standard library; no dependency on fluxibri_core at runtime.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request

logger = logging.getLogger("haru_mlx.gate")


class Grant:
    """One live voice session. ``seconds_left`` is the gate's word, not ours."""

    def __init__(self, gate_url: str, model: str, timeout: float = 5.0):
        base = gate_url.rstrip("/")
        # GATE_URL is historically the BASE (…:8091) — chain appends /v1 to
        # the chat path itself; a caller (my probe, 2026-12-02) handed
        # ".../v1" here and the grant POSTed /v1/v1/session into a 404.
        # Accept both spellings.
        if base.endswith("/v1"):
            base = base[:-3].rstrip("/")
        self.gate_url = base
        self.model = model
        self.timeout = timeout
        self.grant_id = ""
        self.seconds_left = 0

    @classmethod
    def from_env(cls):
        """None when no gate is configured; standalone stays the default."""
        url = os.environ.get("GATE_URL", "").strip()
        if not url:
            return None
        model = os.environ.get("GATE_MODEL") or os.environ.get(
            "HARU_GATE_MODEL", "voice:chain")
        return cls(url, model)

    def _post(self, path: str, body: dict) -> tuple[int, dict]:
        request = urllib.request.Request(
            self.gate_url + path,
            data=json.dumps(body).encode("utf-8"), method="POST",
            headers={"content-type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return response.status, json.loads(response.read() or b"{}")
        except urllib.error.HTTPError as error:
            try:
                payload = json.loads(error.read() or b"{}")
            except ValueError:
                payload = {}
            return error.code, payload
        except (urllib.error.URLError, OSError, ValueError) as error:
            # A gate we cannot reach is a gate that has not said yes.
            return 0, {"error": {"message": str(error)}}

    def start(self) -> tuple[bool, str]:
        """Ask for the session. (True, "") only on a live grant."""
        status, body = self._post("/v1/session", {"capability": "voice"})
        if status == 200 and body.get("grant_id"):
            self.grant_id = body["grant_id"]
            self.seconds_left = int(body.get("seconds_left", 0))
            logger.info("gate: granted for %d s (%s)", self.seconds_left, body.get("model"))
            return True, ""
        reason = (body.get("error") or {}).get("message") or "gate refused"
        logger.info("gate: refused (%s)", reason)
        return False, reason

    def renew(self) -> tuple[bool, str]:
        """Ask to extend. Any answer other than 200 ends the session."""
        if not self.grant_id:
            return False, "no grant"
        status, body = self._post("/v1/session/renew", {"grant_id": self.grant_id})
        if status == 200:
            self.seconds_left = int(body.get("seconds_left", 0))
            return True, ""
        reason = (body.get("error") or {}).get("message") or ("gate HTTP %d" % status)
        self.grant_id = ""
        return False, reason

    def end(self) -> None:
        if self.grant_id:
            self._post("/v1/session/end", {"grant_id": self.grant_id})
            self.grant_id = ""
