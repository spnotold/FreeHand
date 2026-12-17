"""Retain a running Freehand worker across T3's *same-session* steering restart."""

import contextlib
import os
import sqlite3
import threading
from pathlib import Path

from freehand import acp

# The JSON-RPC cancel itself has no reason. Never infer a steer from timing or
# the user's text. Match T3's committed, currently leased restart for this exact
# Freehand session. No polling, no access to message contents, no database writes.
SQL = """
SELECT e.effect_id, n.attempt_id
FROM orchestration_v2_effect_outbox e
JOIN orchestration_v2_projection_run_attempts a
  ON a.attempt_id = json_extract(e.payload_json, '$.interruptedAttemptId')
JOIN orchestration_v2_projection_runs r ON r.run_id = a.run_id
JOIN orchestration_v2_projection_run_attempts n
  ON n.attempt_id = json_extract(r.payload_json, '$.activeAttemptId')
WHERE e.thread_id = :tid AND e.status = 'running' AND e.effect_type = 'provider-turn.restart'
  AND json_extract(e.payload_json, '$.sessionTransition') IS NULL
  AND json_extract(e.payload_json, '$.runId') = r.run_id
  AND json_extract(e.payload_json, '$.providerThreadId') = r.provider_thread_id
  AND e.thread_id = a.thread_id AND r.thread_id = e.thread_id AND n.thread_id = e.thread_id
  AND a.status = 'superseded' AND json_extract(a.payload_json, '$.nativeThreadId') = :sid
  AND a.provider_thread_id = r.provider_thread_id AND r.provider_thread_id = n.provider_thread_id
  AND r.status = 'starting' AND r.provider_instance_id = 'freehand'
  AND json_extract(r.payload_json, '$.modelSelection.model') = :model
  AND NOT EXISTS (SELECT 1 FROM json_each(r.payload_json, '$.modelSelection.options') o
                  WHERE json_extract(o.value,'$.id')='reasoning_effort'
                    AND json_extract(o.value,'$.value') IS NOT :effort)
  AND n.run_id = a.run_id AND n.attempt_ordinal = a.attempt_ordinal + 1
  AND n.status = 'pending' AND json_extract(n.payload_json, '$.reason') = 'steering_restart'
  AND NOT EXISTS (SELECT 1 FROM orchestration_v2_effect_outbox i WHERE i.thread_id=e.thread_id
                  AND i.status IN ('pending','running') AND i.effect_type='provider-turn.interrupt')
LIMIT 2
"""


# Before sending the new prompt T3 promotes the replacement attempt to
# 'running'; the outbox can also be settled by the time stdin is read.
RESUME_SQL = """
SELECT e.effect_id, n.attempt_id
FROM orchestration_v2_effect_outbox e
JOIN orchestration_v2_projection_runs r ON r.run_id=json_extract(e.payload_json, '$.runId')
JOIN orchestration_v2_projection_run_attempts n ON n.attempt_id=json_extract(r.payload_json, '$.activeAttemptId')
WHERE e.effect_id=:eid AND e.thread_id=:tid AND r.thread_id=e.thread_id
  AND e.status IN ('running','succeeded') AND r.status IN ('starting','running')
  AND n.status IN ('pending','running') AND n.attempt_id=:aid
"""


def restart(ctl, ticket=None):
    try:
        tid = os.getenv("T3CODE_THREAD_ID")
        home = os.getenv("T3CODE_HOME")
        if not tid or not home or not os.path.isabs(home):
            return None
        db = Path(home) / "userdata/statev2.sqlite"
        with contextlib.closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True, timeout=0.04)) as con:
            if ticket:
                rows = con.execute(RESUME_SQL, {"tid": tid, "eid": ticket[0], "aid": ticket[1]}).fetchall()
            else:
                cfg = ctl.agent.cfg
                rows = con.execute(
                    SQL,
                    {"tid": tid, "sid": ctl.dir.name, "model": cfg["model"], "effort": cfg.get("reasoning_effort")},
                ).fetchall()
        return rows[0] if len(rows) == 1 else None
    except (OSError, sqlite3.Error, KeyError, ValueError):
        return None


NOTE = (
    "[T3] The user sent a follow-up during the current task. Treat it as steering, not a "
    "cancellation. Apply corrections and respect explicit changes of goal or requests to stop. "
    "Answer side questions, then continue all compatible unfinished work. Before finishing, "
    "check the original request and every follow-up; report results or blockers for each. "
    "Do not repeat completed actions."
)
TIMEOUT = 4.0  # bound a lost replacement prompt, never used for deciding whether to stop


class Bridge:
    def __init__(self, conv):
        self.c, self.ctl = conv, conv.ctl
        ctl = conv.ctl
        self.base = super(Conversation, conv)
        self.route = self.ticket = self.last = None
        self.ending = self.remind = False
        self.ready = threading.Event()
        self.ready.set()
        self.held = []
        ctl.agent.turn_gate = self.ready

    def event(self, ev):
        with self.c.lock:
            kind = ev["type"]
            if kind == "turn_end":
                self.ending = True
            elif kind == "user":
                self.ending = False
                if ev.get("queued") or ev.get("queue_id"):
                    self.remind = True
            elif kind == "model_call" and self.remind:
                # Worker thread only, after the actual user input is present.
                # Does not alter saved user text, system prefix or the cache key.
                self.remind = False
                self.ctl.agent.append_note(NOTE)
            if self.ticket and kind in ("text", "reasoning", "tool_start", "tool_end", "retry", "transport_fallback"):
                self.held.append(ev)
                return
            if self.ticket and kind == "tool_output":
                return  # tool_end contains the complete output
            self.base.event(ev)

    def finish(self, _original_id, reply):
        # ACP calls this with conv.lock held after joining the real worker.
        route, self.route = self.route, None
        if route:
            rid, finish = route
            finish(rid, reply)

    def handoff(self):
        """Only called on a wire cancel, never close(), shutdown or timeout."""
        ticket = restart(self.ctl)
        if not ticket or ticket == self.last:
            return False
        with self.ctl.lock, self.c.lock:
            if (
                not self.route
                or not self.c.active
                or self.c.cancelled
                or not self.ctl.busy
                or self.ctl.stopping
                or self.ending
                or self.ticket
            ):
                return False
            self.last = self.ticket = ticket
            self.ready.clear()
            self.timer = threading.Timer(TIMEOUT, self.abandon, (ticket,))
            self.timer.daemon = True
            self.timer.start()
            rid, finish = self.route
            self.route = None
            # Only the old *RPC* ends. T3 can now send its replacement request.
            finish(rid, {"result": {"stopReason": "cancelled"}})
            return True

    def release(self):
        self.timer.cancel()
        self.ticket = None
        self.held.clear()
        self.ready.set()

    def abandon(self, ticket):
        with self.ctl.lock:
            with self.c.lock:
                if not ticket or ticket != self.ticket:
                    return
            self.cancel()

    def cancel(self):
        with self.ctl.lock:
            try:
                self.base.cancel()
            finally:
                if self.ticket:
                    self.release()

    def prompt(self, rid, blocks, finish):
        if self.ticket:
            try:
                return self.followup(rid, blocks, finish)
            except Exception:
                self.abandon(self.ticket)
                raise
        return self.normal(rid, blocks, finish)

    def normal(self, rid, blocks, finish, *, reminder=False):
        with self.c.lock:
            if self.c.active:
                raise acp.RpcError(-32000, "A prompt is already running in this session.")
            self.route = (rid, finish)
            self.ending, self.remind = False, reminder
        try:
            return self.base.prompt(rid, blocks, self.finish)
        except Exception:
            self.route = None
            raise

    def followup(self, rid, blocks, finish):
        text, images = acp.content(blocks)
        match = restart(self.ctl, self.ticket)
        with self.ctl.lock, self.c.lock:
            if not self.ticket or self.ticket != match or self.c.cancelled:
                raise acp.RpcError(-32603, "Steering request changed or expired; resend the message.")
            # ctl.work() can already be leaving its final turn. Never enqueue
            # behind its last inbox check; join outside both locks instead.
            if self.c.active and self.ctl.busy and not self.ending:
                self.ctl.send(text, images, mode="steer")
                self.route = (rid, finish)
                for ev in self.held:
                    self.base.event(ev)
                self.release()
                return
            waiter = self.c.finished
            self.release()
        if waiter:
            waiter.join(timeout=2)
        return self.normal(rid, blocks, finish, reminder=True)


class Conversation(acp.Conversation):
    """Route T3 replacement turns without intercepting ordinary ACP or replacing methods."""

    def __init__(self, ctl, broker, write):
        super().__init__(ctl, broker, write)
        ctl.agent.t3 = True
        self.resume_context = None
        self.t3_steering = Bridge(self) if os.getenv("T3CODE_THREAD_ID") and os.getenv("T3CODE_HOME") else None

    def prompt(self, rid, blocks, finish):
        if self.resume_context:
            from . import resume

            resume.prepare(self, blocks, self.resume_context)
            self.resume_context = None
        return (self.t3_steering or super()).prompt(rid, blocks, finish)

    def event(self, ev):
        return (self.t3_steering or super()).event(ev)

    def cancel(self):
        return (self.t3_steering or super()).cancel()
