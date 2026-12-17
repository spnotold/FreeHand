"""Offline Responses transport tests. No network or credentials."""

import socket
import tempfile
import threading
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import ClassVar
from unittest.mock import patch

from freehand.runtime import incremental as f


class Wire:
    frames: ClassVar[list] = []
    mode = "ok"
    waiting = threading.Event()

    def __init__(self, url, headers, timeout, on_socket):
        self.sock, self.peer = socket.socketpair()
        self.closed, self._buf = False, b""
        on_socket(self.sock)

    def send_json(self, frame):
        self.frames.append((self, frame))
        rid = "resp-" + str(len(self.frames))
        item = {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "OK"}]}
        if self.mode == "tool":
            item = {"type": "function_call", "call_id": "call", "name": "bash", "arguments": "{}"}
        self.events = [
            {"type": "response.created", "response": {"id": rid}},
            {"type": "response.output_item.done", "item": item},
            {"type": "response.completed", "response": {"id": rid, "status": "completed", "output": [item]}},
        ]
        if self.mode == "conflict":
            self.events[-1]["response"]["output"] = [dict(item, content=[])]
        if self.mode == "wrong":
            self.events[-1]["response"]["id"] = "stale"
        if self.mode == "expired":
            self.events = [{"type": "error", "error": {"code": "previous_response_not_found"}}]
        if self.mode == "partial":
            self.events.pop()

    def recv_json(self):
        if self.mode == "wait":
            self.waiting.set()
            self.sock.recv(1)
            raise f.ws.Closed("stopped")
        if not self.events:
            raise f.ws.Closed("interrupted")
        return self.events.pop(0)

    def _send(self, *args):
        pass

    def close(self):
        self.closed = True
        self.sock.close()
        self.peer.close()


def user(text="NEXT"):
    return {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}


class Transport(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.enterContext(patch.object(f.ws, "WebSocket", Wire))
        self.http = self.enterContext(patch.object(f.p, "_post", return_value={"status": "completed", "output": []}))
        Wire.mode = "ok"
        Wire.frames.clear()
        Wire.waiting.clear()
        self.a = self.make("one")

    def make(self, name):
        a = f.runtime.Agent(Path(self.dir.name) / name)
        a.cfg.update(
            model="gpt-6.3-astra",
            api_base=f.URL[:-10],
            auth="api_key",
            api_key_env="FREEHAND_CLIPROXY_API_KEY",
            stream=True,
            reasoning_effort="high",
        )
        a.sending = a.observe = lambda *args, **kwargs: None
        a.items = [user("FIRST")]
        self.addCleanup(a.cancel)
        return a

    def send(self, a=None, token="key"):
        a = a or self.a
        o = a.provider.send(a, token, "api_key")
        a.items.extend(a.provider.digest(o)[0])

    def test_tool_and_steer(self):
        Wire.mode = "tool"
        self.send()
        self.a.queue_message("EXTRA")
        self.a.items += [self.a.provider.tool_result("call", "DONE"), user(self.a.take_pending()[0][0])]
        Wire.mode = "ok"
        self.send()
        self.assertIs(Wire.frames[0][0], Wire.frames[1][0])
        frame = Wire.frames[-1][1]
        self.assertEqual(frame["previous_response_id"], "resp-1")
        self.assertEqual(frame["input"], self.a.items[-3:-1])
        self.assertFalse(frame["store"])

    def test_mutation(self):
        for change in ("edit", "compact", "effort", "tools", "model", "session", "account", "close", "extra"):
            with self.subTest(change=change):
                a = self.make(change)
                self.send(a)
                old = Wire.frames[-1][0]
                if change == "edit":
                    a.items[0] = user("OTHER")
                if change == "compact":
                    a.items = [user("SUMMARY")]
                if change == "effort":
                    a.cfg["reasoning_effort"] = "low"
                if change == "tools":
                    a.user = not a.user
                if change == "model":
                    a.cfg["model"] = "gpt-6.2-sol"
                if change == "session":
                    a.meta["session_id"] = str(uuid.uuid4())
                if change == "close":
                    old.close()
                if change == "extra":
                    old._buf = b"pending unsolicited data"
                a.items.append(user())
                self.send(a, "other" if change == "account" else "key")
                self.assertTrue(old.closed)
                self.assertNotIn("previous_response_id", Wire.frames[-1][1])

    def test_repeated_call(self):
        Wire.mode = "tool"
        self.send()
        self.a.items.append(self.a.provider.tool_result("call", "DONE"))
        with self.assertRaises(f.p.StreamInterrupted):
            self.send()
        self.assertTrue(Wire.frames[-1][0].closed)
        self.http.assert_not_called()

    def test_wrong_tool_result(self):
        Wire.mode = "tool"
        self.send()
        Wire.mode = "ok"
        self.a.items.append(self.a.provider.tool_result("unrelated", "STALE"))
        self.send()
        self.assertTrue(Wire.frames[0][0].closed)
        self.assertNotIn("previous_response_id", Wire.frames[-1][1])

    def test_idle_expiry(self):
        with patch.object(f, "IDLE", 0.02):
            self.send()
        slot = self.a.provider._local_ws.idle
        slot[-1].join(1)
        self.assertTrue(slot[0].closed)
        self.assertIsNone(self.a.provider._local_ws.idle)

    def test_stop(self):
        self.send()
        self.a.items.append(user())
        Wire.mode = "wait"
        with ThreadPoolExecutor(1) as ex:
            task = ex.submit(self.send)
            self.assertTrue(Wire.waiting.wait(1))
            self.a.cancel()
            with self.assertRaises(f.runtime.Cancelled):
                task.result(1)
        self.http.assert_not_called()
        self.assertIsNone(self.a.provider._local_ws.idle)

    def test_stale(self):
        self.send()
        self.a.items.append(user())
        Wire.mode = "expired"
        self.send()
        self.http.assert_called_once()
        self.assertEqual(self.http.call_args.args[3], self.a.provider.body(self.a, False))
        self.assertNotIn("previous_response_id", self.http.call_args.args[3])
        self.assertTrue(Wire.frames[-1][0].closed)

    def test_isolation(self):
        other = self.make("two")
        with ThreadPoolExecutor(2) as ex:
            list(ex.map(self.send, (self.a, other)))
            self.assertIsNot(Wire.frames[0][0], Wire.frames[1][0])
            for a in (self.a, other):
                a.items.append(user())
            list(ex.map(self.send, (self.a, other)))
        for conn, b in Wire.frames[2:]:
            index = next(i for i, (c, _) in enumerate(Wire.frames) if c is conn)
            self.assertEqual(b["previous_response_id"], "resp-" + str(index + 1))

    def test_fail_closed(self):
        for mode in ("wrong", "partial", "conflict"):
            Wire.mode = mode
            with self.assertRaises(f.p.StreamInterrupted):
                self.send(self.make(mode))
        self.http.assert_not_called()

    def test_bypass(self):
        for model in ("gemini-4-neon", "stepthesis/step-5"):
            self.a.cfg["model"] = model
            self.send()
        self.assertEqual(self.http.call_count, 2)
        self.assertFalse(Wire.frames)


if __name__ == "__main__":
    unittest.main()
