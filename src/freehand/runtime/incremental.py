"""One Responses socket per Freehand provider, never a pool keyed by prompt_cache_key."""

import hashlib
import json
import os
import select
import threading
import time
import uuid

from freehand.runtime import agent as runtime
from freehand.runtime import providers as p
from freehand.runtime import wsclient as ws

URL = "http://127.0.0.1:8317/v1/responses"
MODELS = {"gpt-6.3-astra", "gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.1-terra"}
IDLE = 90


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).digest()


def eligible(a, url, headers, b):
    return (
        os.getenv("FREEHAND_LOCAL_WS") != "0"
        and url == URL
        and type(a) is runtime.Agent
        and type(a.provider) is p.Responses
        and a.cfg.get("api_key_env") == "FREEHAND_CLIPROXY_API_KEY"
        and a.cfg.get("auth") == "api_key"
        and headers.get("Authorization")
        and b.get("model") in MODELS
        and b.get("store") is False
        and b.get("stream") is True
        and b.get("prompt_cache_key")
        and headers.get("session_id")
        and not {"previous_response_id", "conversation", "background"} & b.keys()
        and a.cfg.get("keep_reasoning_items", True)
        and not a._compacting
        and not a._ws_off
        and a.cfg.get("max_turns") != 1
        and not a._summary_request
        and a.cfg.get("mid_turn_steering") not in (True, "on")
        and a.cfg.get("reasoning_effort") != "persistent"
        and "local_deadline" not in a.meta
        and isinstance(b.get("input"), list)
        and b["input"]
    )


def projection(provider, response):
    """Exactly the output that digest -> body will append. No fuzzy text matching."""
    out = response.get("output") or []
    if not out or response.get("status") != "completed" or response.get("error"):
        return None
    for it in out:
        kind = it.get("type")
        if kind not in ("message", "function_call", "reasoning"):
            return None
        if kind == "message" and it.get("role") != "assistant":
            return None
        if kind == "reasoning" and not it.get("encrypted_content"):
            return None
        if it.get("status", "completed") != "completed":
            return None
    kept, calls, text = provider.digest(response)
    if len(kept) != len(out) or not (calls or text.strip()):
        return None
    return [{k: v for k, v in it.items() if k != "id"} for it in kept]


def valid_tail(tail, pending):
    seen = []
    for it in tail:
        if it.get("type") == "function_call_output":
            seen.append(it.get("call_id"))
        elif it.get("type") != "message" or it.get("role") not in ("user", "developer"):
            return False
    return bool(tail) and seen == pending


def clean(conn):
    # Buffered data, a pending unsolicited frame, EOF or a local close all disqualify a socket.
    if conn.closed or conn._buf or conn.sock.fileno() < 0:
        return False
    check = select.poll()
    check.register(conn.sock, select.POLLIN)
    return not check.poll(0)


def finish(conn):
    # Only for drained sockets. Do not wait for a close reply or write on a cancelled stream.
    try:
        conn.sock.settimeout(0.05)
        conn._send(8, b"\x03\xe8")
    except (OSError, ws.Closed):
        pass
    finally:
        conn.close()


class Chain:
    def __init__(self):
        self.busy = threading.Lock()
        self.lock = threading.Lock()
        self.idle = None
        self.retry_at = 0

    def take(self):
        with self.lock:
            slot, self.idle = self.idle, None
            if slot:
                slot[-1].cancel()
            return slot

    def clear(self, expected=None):
        with self.lock:
            if not self.idle or (expected and self.idle[0] is not expected):
                return
            slot, self.idle = self.idle, None
            slot[-1].cancel()
        finish(slot[0])

    def save(self, a, conn, scope, items, result):
        added = projection(a.provider, result)
        if not added:
            return False
        pending = [i["call_id"] for i in added if i["type"] == "function_call"]
        history = items + added
        timer = threading.Timer(IDLE, self.clear, (conn,))
        timer.daemon = True
        slot = conn, scope, result["id"], len(history), digest(history), pending, timer
        with self.lock:
            if a._cancel.is_set():
                return False
            timer.start()
            self.idle = slot
        return True

    def exchange(self, a, headers, body, read):
        items = body["input"]
        opts = {k: v for k, v in body.items() if k not in ("input", "stream")}
        scope = digest([URL, headers, a.meta["session_id"], a.cfg.get("connection_id"), opts])
        frame = dict(opts, type="response.create", input=items)
        slot = self.take()
        conn = slot[0] if slot else None
        progress = False
        try:
            if slot:
                _, old, prev, n, prefix, pending, _ = slot
                if (
                    scope == old
                    and len(items) > n
                    and valid_tail(items[n:], pending)
                    and digest(items[:n]) == prefix
                    and clean(conn)
                ):
                    frame.update(previous_response_id=prev, input=items[n:])
                else:
                    # Without a previous id CLIProxy may APPEND; full replay always needs a new socket.
                    finish(conn)
                    conn = None
            timeout = p.response_timeout(a)
            a._last_transport = "websocket"
            with p._SocketTracker(a) as tracker:
                if conn is None:
                    h = {**headers, "User-Agent": a.user_agent, "X-Client-Request-Id": str(uuid.uuid4())}
                    conn = ws.WebSocket("ws" + URL[4:], h, timeout=min(timeout, 10), on_socket=tracker.track)
                else:
                    tracker.track(conn.sock)
                a._check_cancel()
                conn.sock.settimeout(min(60, timeout))
                a._response_started = True
                conn.send_json(frame)
                current = terminal = None

                # Leave _steer alone. ACP's verified restart queues one whole input via the inbox;
                # it must not also inject a second response into this single-flight stream.
                def lines():
                    nonlocal current, progress, terminal
                    while True:
                        event = conn.recv_json()
                        if not isinstance(event, dict) or not isinstance(event.get("type"), str):
                            raise ws.Closed("invalid frame")
                        kind = event.get("type", "")
                        if kind not in ("ping", "keepalive"):
                            watch.data()
                        if kind == "response.created":
                            rid = (event.get("response") or {}).get("id")
                            if current or not rid or rid == frame.get("previous_response_id"):
                                raise ws.Closed("unexpected response")
                            current = rid
                            conn.sock.settimeout(timeout)
                        if kind.startswith(("response.output", "response.reasoning")):
                            progress = True
                            if not current or event.get("response_id", current) != current:
                                raise ws.Closed("unexpected output")
                        if kind in ("response.completed", "response.incomplete"):
                            if not current or (event.get("response") or {}).get("id") != current:
                                raise ws.Closed("mismatched terminal response")
                            terminal = event["response"].get("output")
                        if kind in ("response.cancelled", "response.canceled"):
                            raise p.StreamInterrupted("response cancelled")
                        # Feed the installed parser: same callbacks, ordering, usage and error handling as SSE.
                        yield b"data: " + json.dumps(event).encode() + b"\n"
                        yield b"\n"

                with p._StallWatch(tracker, p.stall_timeout(a)) as watch:
                    result = read(lines())
            a._check_cancel()
            if terminal and digest(terminal) != digest(result.get("output")):
                raise p.StreamInterrupted("conflicting streamed and terminal output")
            calls = [it.get("call_id") for it in result.get("output", []) if it.get("type") == "function_call"]
            if (
                not all(calls)
                or len(set(calls)) != len(calls)
                or set(calls).intersection(it.get("call_id") for it in items if it.get("type") == "function_call")
            ):
                raise p.StreamInterrupted("duplicated or missing call id")
            if self.save(a, conn, scope, items, result):
                conn = None
            return result
        except ws.HandshakeError as exc:
            if exc.status in (401, 403, 429):
                raise p.HTTPStatusError(exc.status, exc.body, p._retry_after(exc.headers)) from None
        except p.StreamFailure as exc:
            if progress or exc.code not in (
                "previous_response_not_found",
                "previous_response_id_not_found",
                "websocket_connection_limit_reached",
                "websocket_error",
            ):
                raise
        except p.StreamInterrupted:
            self.retry_at = time.monotonic() + IDLE
            raise
        except (ws.Closed, OSError, json.JSONDecodeError) as exc:
            if progress:
                self.retry_at = time.monotonic() + IDLE
                raise p.StreamInterrupted("WebSocket ended before completion") from exc
        finally:
            if conn:
                conn.close()
        # No output was delivered. The caller still owns the exact unmodified full request.
        self.retry_at = time.monotonic() + IDLE
        a._check_cancel()
        a.observe("transport_fallback", message="WebSocket unavailable; using HTTP.", detail="")
        a._last_transport, a._response_started = "http", False
        return p._post(a, URL, headers, body, read)


def post(agent, url, headers, body, read_stream):
    provider = getattr(agent, "provider", None)
    if not eligible(agent, url, headers, body):
        old = getattr(provider, "_local_ws", None)
        if old:
            old.clear()
        return p._post(agent, url, headers, body, read_stream)
    state = getattr(provider, "_local_ws", None)
    if state is None:
        state = provider._local_ws = Chain()
    with state.busy:
        agent._check_cancel()
        if time.monotonic() < state.retry_at:
            return p._post(agent, url, headers, body, read_stream)
        return state.exchange(agent, headers, body, read_stream)
