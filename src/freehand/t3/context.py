"""Report live context usage independently of token billing."""

from freehand import session


class Gauge:
    def __init__(self, conv):
        self.conv = conv
        self.last = None
        conv.ctl.listeners.append(self.on_event)

    def on_event(self, event):
        # model_call is *before* a request. tool_start and turn_end see the
        # input count returned by that request. Never inspect stream chunks.
        if event.get("type") in ("tool_start", "turn_end", "model_call", "compaction", "context_edit"):
            if self.conv.active and not getattr(getattr(self.conv, "t3_steering", None), "ticket", None):
                self.publish()
        elif event.get("type") == "external" and event.get("done"):
            self.publish()

    def publish(self):
        try:
            agent = self.conv.ctl.agent
            if self.conv.ctl.closed or getattr(agent, "_compacting", False):
                return
            # Match Freehand's gauge, including its temporary post-edit estimate.
            # account() clears context_est on the next measured response.
            used = getattr(agent, "context_est", None)
            if used is None:
                used = agent.meta.get("last_context_tokens")
            if type(used) is not int or used <= 0:
                return  # no measurement yet; never replace a valid reading with zero
            size = agent.cfg.get("context_window") or session.context_window(agent.cfg["model"])
            if type(size) is not int or size <= 0 or self.last == (used, size):
                return
            self.conv.update(sessionUpdate="usage_update", used=used, size=size)
            self.last = (used, size)
        except (AttributeError, KeyError, TypeError, ValueError, OSError, RuntimeError):
            return  # Optional telemetry must not interrupt a model call or session.
