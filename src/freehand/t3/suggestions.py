"""Freehand -> T3 next-message suggestions. Only loaded by the local T3 ACP adapter."""

import json
import os
import re
import threading
from pathlib import Path

KEY = "freehand.local/nextPrompt"


def recent(directory):
    # Bound the cost even on very long T3 sessions. Do not load tool histories,
    # images, transcript.json or the whole journal to get a few recent turns.
    with (directory / "log/journal.jsonl").open("rb") as f:
        offset = max(0, f.seek(0, 2) - 2 * 1024 * 1024)
        f.seek(offset)
        if offset:
            f.readline(2 * 1024 * 1024)
        for line in f:
            try:
                ev = json.loads(line)
            except (ValueError, UnicodeError):
                continue
            if ev.get("kind") in ("user", "assistant"):
                yield {"type": ev["kind"], "text": ev.get("text", "")}


def public_history(entries):
    # T3 wraps the first user turn with instructions. Never submit those, ACP
    # metadata, calls, tool outputs, internal thoughts or images as the request.
    rows = []
    for ev in entries:
        kind = ev.get("type")
        if kind not in ("user", "assistant") or ev.get("cut"):
            continue
        text = (ev.get("text") or "").strip()
        if kind == "user":
            match = re.search(r"<user_request>\s*(.*?)\s*</user_request>", text, re.DOTALL)
            if match:
                text = match.group(1)
            elif any(
                tag in text
                for tag in (
                    "<t3_code_instructions>",
                    "<runtime_info>",
                    "<project_instructions",
                    "<user_instructions",
                    "<pull_request_linking>",
                )
            ):
                continue
            else:
                text = re.sub(r"^<context>.*?</context>\s*", "", text, flags=re.DOTALL)
            if "<assistant_citations>" in text:
                text = re.sub(r"<assistant_citations>.*?</assistant_citations>", "", text, flags=re.DOTALL).strip()
            if text.startswith("/") or "<mcp_servers>" in text or "<context>" in text:
                continue
        if text:
            # Only the final assistant message, not the streamed progress reports.
            if kind == "assistant" and rows and rows[-1]["type"] == "assistant":
                rows.pop()
            rows.append({"type": kind, "text": text})
    return rows[-8:]


def enabled():
    try:
        root = Path(os.environ["T3CODE_HOME"])
        settings = json.loads((root / "userdata/settings.json").read_text())
        # This T3 version omits the default true from its sparse settings.
        return settings.get("promptSuggestionsEnabled", True) is True
    except (OSError, KeyError, ValueError, AttributeError):
        return False


def predict(conv, turn, ticket):
    # Scheduled only after the normal ACP result is already on the wire. The
    # controller cancels its own suggestion upon a new message, switch or close.
    from freehand import suggestions

    ctl = conv.ctl

    def current():
        return (
            not ctl.closed
            and not ctl.busy
            and not ctl.elsewhere
            and not conv.active
            and ctl.suggestion_turn == turn
            and ctl.agent.cfg.get("next_question") is not False
        )

    def deliver(result):
        try:
            with ctl.lock:
                if result.get("turn") != turn or result.get("status") != "ready" or not current() or not enabled():
                    return
                text = suggestions.clean(result["text"])
                if not text:
                    return
                meta = {"_meta": {KEY: ticket}} if ticket else {}
                conv.update(
                    sessionUpdate="prompt_suggestions_update",
                    suggestions=[{"prompt": [{"type": "text", "text": text}]}],
                    **meta,
                )
        except (OSError, RuntimeError, KeyError, TypeError, ValueError, AttributeError):
            return

    try:
        if not current() or not enabled():
            return
        entries = public_history(recent(ctl.dir))
        if not entries or entries[-1]["type"] != "assistant" or not any(e["type"] == "user" for e in entries):
            return
        with ctl.lock:
            if not current() or not enabled():
                return
            predictor = ctl.suggestions
            if predictor.saved.get("turn") == turn:
                return
            predictor.publish = deliver
            predictor.request(turn, ctl.agent.cfg, entries)
    except (OSError, RuntimeError, KeyError, TypeError, ValueError, AttributeError):
        return  # Optional; no retry, no effect on the original reply.


class SuggestionsMixin:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._next_cap = None
        self._next_pending = {}

    def dispatch(self, method, params, rid):
        if method == "initialize" and not self.initialized:
            result = super().dispatch(method, params, rid)
            try:
                cap = params["clientCapabilities"]["session"]["promptSuggestions"]
                if isinstance(cap, dict) and params["clientInfo"]["name"] == "t3-code":
                    self._next_cap = cap
            except (KeyError, TypeError):
                pass
            return result
        if method == "session/prompt" and self._next_cap is not None:
            try:
                meta = self._next_cap.get("_meta") or {}
                ticket = (params.get("_meta") or {}).get(KEY)
                # Our T3 plugin sends one unique ticket per eligible turn.
                # Future native clients can instead use just the standard ACP capability.
                if meta.get(KEY) != 1 or (isinstance(ticket, str) and re.fullmatch(r"[a-f0-9-]{36}", ticket)):
                    self._next_pending[rid] = (self.sessions[params["sessionId"]], ticket)
            except (TypeError, KeyError, AttributeError):
                pass
        try:
            return super().dispatch(method, params, rid)
        except Exception:
            self._next_pending.pop(rid, None)
            raise

    def finish(self, rid, reply):
        route = self._next_pending.pop(rid, None)
        result = super().finish(rid, reply)
        if route and (reply.get("result") or {}).get("stopReason") == "end_turn":
            try:
                conv, ticket = route
                turn = conv.ctl.suggestion_turn
                if turn:
                    delay = threading.Timer(0.25, predict, (conv, turn, ticket))
                    delay.daemon = True
                    delay.start()
            except (RuntimeError, AttributeError):
                return result
        return result
