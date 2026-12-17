"""Local only. Real JSON-RPC server + workers; fixture T3 state and simulated model."""

import json
import os
import sqlite3
import threading
import time
from pathlib import Path

from freehand.t3 import steering
from freehand.t3.server import ModelServer as Server

home = Path.home()
model = "gpt-6.3-astra"
opts = {
    "model": model,
    "api_base": "http://127.0.0.1:1/v1",
    "api_key_env": "OFFLINE_KEY",
    "reasoning_effort": "high",
    "next_question": False,
    "mid_turn_steering": "off",
    "auto_title": False,
}
db = Path(os.environ["T3CODE_HOME"]) / "userdata/statev2.sqlite"
db.parent.mkdir(parents=True)
sql = sqlite3.connect(db)
sql.executescript("""
 CREATE TABLE orchestration_v2_effect_outbox(effect_id TEXT PRIMARY KEY,thread_id,effect_type,payload_json,status);
 CREATE TABLE orchestration_v2_projection_runs(run_id TEXT PRIMARY KEY,thread_id,provider_instance_id,provider_thread_id,status,payload_json);
 CREATE TABLE orchestration_v2_projection_run_attempts(attempt_id TEXT PRIMARY KEY,thread_id,run_id,attempt_ordinal,provider_thread_id,status,payload_json);
""")


def restart(sid, n, case=""):
    tid = "other" if case == "thread" else "offline-test"
    kind = "provider-turn.interrupt" if case == "interrupt" else "provider-turn.restart"
    payload = {"runId": "run", "interruptedAttemptId": "old", "providerThreadId": "p"}
    if case == "switch":
        payload["sessionTransition"] = {"type": "replace"}
    with sql:
        sql.execute("delete from orchestration_v2_effect_outbox")
        sql.execute(
            "insert into orchestration_v2_effect_outbox values (?,?,?,?,?)",
            ("e" + str(n), tid, kind, json.dumps(payload), "succeeded" if case == "stale" else "running"),
        )
        run = {
            "activeAttemptId": "next",
            "modelSelection": {
                "model": model,
                "options": [{"id": "reasoning_effort", "value": "xhigh" if case == "effort" else "high"}],
            },
        }
        sql.execute(
            "insert or replace into orchestration_v2_projection_runs values (?,?,?,?,?,?)",
            ("run", tid, "freehand", "p", "starting", json.dumps(run)),
        )
        sql.executemany(
            "insert or replace into orchestration_v2_projection_run_attempts values (?,?,?,?,?,?,?)",
            [
                (
                    "old",
                    tid,
                    "run",
                    n,
                    "p",
                    "superseded",
                    json.dumps({"nativeThreadId": "other" if case == "sid" else sid}),
                ),
                ("next", tid, "run", n + 1, "p", "pending", json.dumps({"reason": "steering_restart"})),
            ],
        )


def started():
    with sql:
        sql.execute("update orchestration_v2_projection_runs set status='running'")
        sql.execute("update orchestration_v2_projection_run_attempts set status='running' where attempt_id='next'")
        sql.execute("update orchestration_v2_effect_outbox set status='succeeded'")


def until(ok):
    end = time.monotonic() + 4
    while not ok():
        assert time.monotonic() < end, "timeout"
        time.sleep(0.01)


def test(case):
    cwd = home / case
    cwd.mkdir()
    out = []
    seen = []
    ready = threading.Event()
    go = threading.Event()
    server = Server(out.append, opts)

    def rpc(rid, method, **params):
        msg = {"jsonrpc": "2.0", "method": method, "params": params}
        if rid is not None:
            msg["id"] = rid
        server.receive(json.dumps(msg).encode())

    def result(rid):
        rows = [m for m in out if m.get("id") == rid]
        assert len(rows) == 1 and "result" in rows[0], (case, rid, rows)
        return rows[0]["result"]

    setup = {"cwd": str(cwd), "mcpServers": []}
    rpc(1, "initialize", protocolVersion=1, clientCapabilities={})
    result(1)
    rpc(2, "session/new", **setup)
    sid = result(2)["sessionId"]
    if case == "reload":
        rpc(3, "session/load", sessionId=sid, **setup)
        result(3)
    conv = server.sessions[sid]

    def prompt(rid, text):
        blocks = [{"type": "text", "text": text}]
        if case == "image" and rid == 11:
            blocks.append(
                {
                    "type": "image",
                    "mimeType": "image/png",
                    "data": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
                }
            )
        rpc(rid, "session/prompt", sessionId=sid, prompt=blocks)

    def cancel():
        rpc(None, "session/cancel", sessionId=sid)

    def fake():
        seen.append(conv.ctl.agent.items.copy())
        if len(seen) == 1 and case != "final":
            cmd = "echo start >>began; for i in {1..240}; do test -f release && break; sleep 0.025; done; echo done >>finished; echo GOOD_RESULT"
            item = {
                "type": "function_call",
                "call_id": "check",
                "name": "bash",
                "arguments": json.dumps(
                    {"command": [cmd, "true"], "max_concurrency": 2, "timeout_s": 9, "description": "offline check"}
                ),
            }
        else:
            if len(seen) == 1:
                ready.set()
                assert go.wait(4)
            item = {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "OK"}]}
        return {
            "status": "completed",
            "output": [item],
            "usage": {"input_tokens": 4, "output_tokens": 2, "total_tokens": 6},
        }

    conv.ctl.agent.call_model = fake
    steering.TIMEOUT = 0.15 if case == "timeout" else 4
    prompt(10, "ORIGINAL")
    until(lambda: ready.is_set() or (cwd / "began").exists() or any(m.get("id") == 10 for m in out))
    assert conv.active, (case, out[-1])
    worker = conv.ctl.worker
    restart(sid, 1, case)
    if case == "missing-db":
        db.rename(db.with_suffix(".away"))
    cancel()
    if case == "missing-db":
        db.with_suffix(".away").rename(db)
    if case in ("thread", "sid", "interrupt", "switch", "effort", "stale", "missing-db"):
        assert conv.cancelled
    else:
        assert not conv.cancelled and conv.t3_steering.ticket, case
        assert result(10)["stopReason"] == "cancelled"
        if case == "close":
            server.close()
        elif case == "stop-gap":
            cancel()
        elif case != "timeout":
            if case == "gap":
                (cwd / "release").touch()
                until(lambda: (cwd / "finished").exists())
                time.sleep(0.06)
                assert len(seen) == 1
            started()
            prompt(11, "EXTRA_1")
            assert worker is conv.ctl.worker and conv.active and not conv.t3_steering.ticket, (case, out[-1])
            if case == "twice":
                restart(sid, 2)
                cancel()
                assert result(11)["stopReason"] == "cancelled"
                started()
                prompt(12, "EXTRA_2")
            if case == "stop-after":
                cancel()
            else:
                (cwd / "release").touch()
                go.set()
    conv.finished.join(4)
    assert not conv.finished.is_alive(), case
    assert result(10)["stopReason"] == "cancelled"
    assert not server._next_pending and not server.pending, (case, server.pending)
    if case != "final":
        assert (cwd / "began").read_text() == "start\n"
    if case in ("twice", "single", "image", "gap", "reload", "final"):
        assert result(12 if case == "twice" else 11)["stopReason"] == "end_turn", (case, out[-1])
        assert len(seen) == 2 and "ORIGINAL" in str(seen[-1]), case
        assert steering.NOTE in str(seen[-1]), (case, str(seen[-1])[-1000:])
        assert "interrupted your previous turn" not in str(seen[-1])
        us = [it["content"][0]["text"] for it in seen[-1] if it.get("role") == "user"]
        assert us[1:] == (["EXTRA_1", "EXTRA_2"] if case == "twice" else ["EXTRA_1"]), us[1:]
        if case == "image":
            assert "data:image/png;base64" in str(seen[-1])
        if case != "final":
            assert (cwd / "finished").read_text() == "done\n"
            assert "GOOD_RESULT" in str([i for i in seen[-1] if i.get("type") == "function_call_output"])
        if case == "single":
            rpc(88, "session/fork", sessionId=sid, **setup)
            assert result(88)["sessionId"] != sid
            prompt(89, "INDEPENDENT")
            conv.finished.join(4)
            assert result(89)["stopReason"] == "end_turn"
    else:
        assert not (cwd / "finished").exists() and len(seen) == 1, case
        if case == "stop-after":
            assert result(11)["stopReason"] == "cancelled"
    if case != "close":
        server.close()
    print("PASS", case, flush=True)


for case in [
    "single",
    "twice",
    "gap",
    "final",
    "image",
    "reload",
    "interrupt",
    "stop-after",
    "stop-gap",
    "timeout",
    "close",
    "switch",
    "effort",
    "thread",
    "sid",
    "stale",
    "missing-db",
]:
    test(case)
