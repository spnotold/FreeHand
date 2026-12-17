"""Freehand ACP server for T3. No profile code, runtime overlays or source fingerprints."""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
import uuid

from freehand import acp, session, usercommands
from freehand.runtime import auth, providers

from . import cache, pstack, resume, slim, usage
from .context import Gauge
from .steering import Conversation
from .suggestions import SuggestionsMixin

_SLASH_HEAD_RE = re.compile(r"^(/[a-z0-9][a-z0-9_-]{0,39})(\s+)", re.IGNORECASE)
# T3 advertises skill entries with "$" and inserts "$name " for a selected skill.
_SKILL_MENTION_RE = re.compile(r"(?<!\S)(?:\$|/skill:)([a-z0-9][a-z0-9_-]{0,39})(?=\s|$)")
_USER_REQUEST_RE = re.compile(r"(<user_request>\s*\n)(.*?)(\n\s*</user_request>)", re.DOTALL)


def _pstack(action, *args):
    if pstack.FREEHAND_HOME != pstack.HOME / ".freehand":
        return
    try:
        action(*args)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"pstack {action.__name__} skipped: {exc}", file=sys.stderr)


def _stable_transcript_path(ctl):
    """On creation only. Agent.tool_bash supplies FREEHAND_SESSION per subprocess."""
    if not hasattr(ctl, "dir") or not hasattr(ctl, "agent"):
        return
    path = ctl.dir / "prompt.md"
    try:
        template = path.read_text(encoding="utf-8")
        if template != session.PROMPT.read_text(encoding="utf-8") + session.INTERACTIVE_NOTE:
            return
        if (
            "{transcript_path}" not in template
            or "$FREEHAND_SESSION" in template
            or str(ctl.dir / "transcript.json") not in ctl.agent.prompt
        ):
            return
        stable = template.replace("{transcript_path}", '"$FREEHAND_SESSION/transcript.json"')
        tmp = path.with_name(".prompt.t3-new")
        tmp.write_text(stable, encoding="utf-8")
        tmp.replace(path)
        ctl.agent.load_prompt()
    except (OSError, AttributeError, ValueError):
        # Allow initialization with the unmodified prompt when the folder is read-only.
        return


def _copied_journal(source, child):
    # A native fork may start with an empty journal or include child-only events.
    try:
        with source.open("rb") as a, child.open("rb") as b:
            while block := b.read(65536):
                if a.read(len(block)) != block:
                    return False
        return True
    except OSError:
        return False


def _sync_gateway_windows(gateway, models, fast_models):
    """Use Freehand's normal model cache. CLIProxy's plain /models only lists IDs."""
    from urllib.parse import urlsplit

    base = gateway["api_base"].rstrip("/")
    if urlsplit(base).hostname not in ("localhost", "127.0.0.1", "::1"):
        return
    key = providers.api_key(gateway.get("api_key_env"))
    data = auth.get_json(base + "/models?client_version=", key, timeout=2)
    windows = {}
    for item in data.get("models", []):
        model = item.get("slug")
        if model in models:
            if any(
                isinstance(tier, dict) and tier.get("id") == "priority" for tier in item.get("service_tiers") or ()
            ):
                fast_models.add(model)
            for field in ("max_context_window", "context_window"):
                size = item.get(field)
                if type(size) is int and 0 < size <= 100_000_000:
                    windows[model] = size
                    break
    if not windows:
        return
    with session._settings_lock():
        path = auth.home() / "models.json"
        cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        known = cache.setdefault("models", {})
        if any(known.get(m, {}).get("context_window") != n for m, n in windows.items()):
            for model, size in windows.items():
                known.setdefault(model, {})["context_window"] = size
            session._atomic_write_json(path, cache)


def _t3_tools(conv):
    slot = getattr(getattr(conv, "broker", None), "slots", {}).get("t3-code")
    if not os.getenv("T3CODE_THREAD_ID") or not hasattr(slot, "request"):
        return
    request = slot.request
    gate = threading.Lock()  # Freehand's single MCP worker rejects overlapping calls.

    def forward(msg, allowed):
        deadline = time.monotonic() + min(msg.get("timeout", 120), 120)
        with gate:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not allowed():
                raise TimeoutError("T3 request expired or cancelled")
            result = request({**msg, "timeout": remaining}, allowed)

        # Keep only user-facing results before the CLI turns them into text.
        tool = msg.get("tool")
        if tool == "tool_call":
            tool = msg["arguments"].get("name")
        key = {"html_render": "htmlRender", "send_to_user": "sentMessage"}.get(tool)
        if key and not result.get("isError"):
            value = (result.get("structuredContent") or {}).get(key)
            with conv.lock:
                if value and conv.active and not conv.cancelled and allowed():
                    conv.update(
                        sessionUpdate="tool_call",
                        toolCallId=uuid.uuid4().hex,
                        title="t3-code." + tool,
                        kind="other",
                        status="completed",
                        rawOutput={key: value},
                    )
        return result

    conv.broker.forward = forward


class ModelServer(SuggestionsMixin, acp.Server):
    conversation_class = Conversation

    def __init__(self, write, overrides=None):
        super().__init__(write, overrides)
        settings = session.read_settings()
        self._local_options = bool(
            settings.get("acp_models")
            and settings.get("gateway")
            and settings.get("acp_default_model") in settings["acp_models"]
        )
        if self._local_options:
            self.gateway = settings["gateway"]
            self.persistent_clock = settings.get("persistent_clock", "auto")
            self.models = settings["acp_models"]
            self.default_model = settings["acp_default_model"]
            self.overrides = {**self.overrides, "model": self.default_model}
            self.model_options = settings.get("model_options", {})
            self.fast_models = set()
            try:
                _sync_gateway_windows(self.gateway, self.models, self.fast_models)
            except (auth.AuthError, OSError, ValueError, KeyError, AttributeError, TypeError, RuntimeError):
                self.fast_models.clear()  # Keep the last cached windows when the catalog is offline.
        self._announce_commands = {}

    def _t3_available_commands(self, conv):
        _pstack(pstack.reconcile)
        project = bool(session.trust(conv.ctl.cwd))
        return [
            {
                "name": ("$" if cmd["kind"] == "skill" else "") + cmd["name"],
                "description": cmd["description"],
            }
            for cmd in usercommands.available(conv.ctl.cwd, project=project)
        ]

    def _expand_command_text(self, conv, text):
        project = bool(session.trust(conv.ctl.cwd))
        match = _USER_REQUEST_RE.search(text)
        request = (match.group(2) if match else text).strip()
        cwd = conv.ctl.cwd
        expanded = None
        names = []
        if request.startswith("/") or _SKILL_MENTION_RE.search(request):
            _pstack(pstack.reconcile)
        if request.startswith("/") and not request.startswith("/skill:"):
            normalized = _SLASH_HEAD_RE.sub(r"\1 ", request, count=1)
            expanded = usercommands.expand(cwd, normalized, project=project)
            names = [normalized.partition(" ")[0][1:].lower()]
        elif "$" in request or "/skill:" in request:
            # Activate only known skills. Never convert a variable into a command,
            # or scan instructions/attachments outside T3's user_request block.
            mentions = [
                m
                for part in re.split(r"```[\s\S]*?(?:```|\Z)|~~~[\s\S]*?(?:~~~|\Z)|`[^`\n]*`", request)
                for m in _SKILL_MENTION_RE.finditer(part)
            ]
            if mentions:
                skills = {c["name"] for c in usercommands.available(cwd, project=project) if c["kind"] == "skill"}
                names = list(dict.fromkeys(m[1] for m in mentions if m[1] in skills))
                first = _SKILL_MENTION_RE.match(request)
                if len(names) == 1 and first and first[1] == names[0]:
                    expanded = usercommands.expand(
                        cwd, "/" + names[0] + " " + request[first.end() :].lstrip(), project=project
                    )
                elif names:
                    # Keep the position of each mention when a request assigns
                    # different tasks to multiple skills.
                    prompts = [usercommands.expand(cwd, "/" + name, project=project) for name in names]
                    if all(prompts):
                        expanded = "\n\n".join([*prompts, request])
        if expanded is None:
            return text
        _pstack(pstack.on_use, cwd, project, names)
        if match:
            return text[: match.start(2)] + expanded + text[match.end(2) :]
        return expanded

    def _expand_prompt_blocks(self, conv, blocks):
        if not isinstance(blocks, list):
            return blocks
        for idx, block in enumerate(blocks):
            if not isinstance(block, dict) or block.get("type") != "text":
                continue
            text = block.get("text")
            if not isinstance(text, str):
                continue
            expanded = self._expand_command_text(conv, text)
            if expanded != text:
                updated = list(blocks)
                updated[idx] = {**block, "text": expanded}
                return updated
        return blocks

    def finish(self, rid, reply):
        announce_sid = self._announce_commands.pop(rid, None)
        out = super().finish(rid, reply)
        if announce_sid is not None and "error" not in reply:
            conv = self.sessions.get(announce_sid)
            if conv is not None:
                try:
                    conv.update(
                        sessionUpdate="available_commands_update",
                        availableCommands=self._t3_available_commands(conv),
                    )
                except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError):
                    return out
        return out

    def _t3_has_fast(self, cfg):
        # Only offer priority for this gateway's advertised models. An existing
        # Fast session must still be able to turn it off if discovery is offline.
        return (
            cfg.get("provider") == providers.RESPONSES
            and cfg.get("api_base") == self.gateway.get("api_base")
            and (cfg["model"] in self.fast_models or cfg.get("service_tier") in ("priority", "fast"))
        )

    def _t3_config_options(self, conv):
        cfg = conv.ctl.agent.cfg
        model = cfg["model"]
        options = [
            {
                "id": "model",
                "name": "Model",
                "category": "model",
                "type": "select",
                "currentValue": model,
                "options": [{"value": model_id, "name": spec["name"]} for model_id, spec in self.models.items()],
            },
            {
                "id": "reasoning_effort",
                "name": "Reasoning effort",
                "category": "thought_level",
                "type": "select",
                "currentValue": cfg["reasoning_effort"],
                "options": [{"value": effort, "name": effort} for effort in self.models[model]["efforts"]],
            },
        ]
        if self._t3_has_fast(cfg):
            options.append(
                {
                    "id": "fastMode",
                    "name": "Fast",
                    "description": "Priority processing uses more quota.",
                    "category": "model_config",
                    "type": "boolean",
                    "currentValue": cfg.get("service_tier") in ("priority", "fast"),
                }
            )
        return options

    def _with_session_options(self, result, sid):
        conv = self.sessions[sid]
        cfg = conv.ctl.agent.cfg
        if cfg["model"] not in self.models:
            self._t3_change_selection(conv, "model", self.default_model)
        model = cfg["model"]
        if cfg["reasoning_effort"] not in self.models[model]["efforts"]:
            self._t3_change_selection(conv, "reasoning_effort", self.model_options[model]["reasoning_effort"])
        options = self._t3_config_options(conv)
        result["configOptions"] = options
        result["models"] = {
            "currentModelId": options[0]["currentValue"],
            "availableModels": [
                {"modelId": choice["value"], "name": choice["name"]} for choice in options[0]["options"]
            ],
        }
        return result

    def _t3_change_selection(self, conv, option, value):
        ctl = conv.ctl
        agent = ctl.agent
        with ctl.lock, conv.lock:
            if conv.active or ctl.busy:
                raise acp.RpcError(-32000, "Wait for the current Freehand prompt to finish.")
            with agent._session_lock():
                cfg = agent.cfg
                config_path = ctl.dir / "config.json"
                saved = json.loads(config_path.read_text(encoding="utf-8"))
                if option == "model":
                    if value not in self.models:
                        raise acp.RpcError(-32602, "Unknown Freehand model.")
                    if value == cfg["model"]:
                        return
                    route = session.gateway_route(value, self.gateway)
                    changes = {
                        **route,
                        "model": value,
                        "gateway": self.gateway,
                        "model_options": self.model_options,
                    }
                    changes.update(session.model_changes({**cfg, **changes}, value))
                    if route["provider"] != agent.provider.name:
                        agent.switch_api(value, **route)
                elif option == "fastMode":
                    if type(value) is not bool or not self._t3_has_fast(cfg):
                        raise acp.RpcError(-32602, "Invalid Fast mode setting for this model.")
                    changes = {"service_tier": "priority" if value else None}
                elif option == "reasoning_effort":
                    if value not in self.models[cfg["model"]]["efforts"]:
                        raise acp.RpcError(-32602, "This model does not offer that reasoning effort.")
                    changes = {"reasoning_effort": value}
                    # Sessions created before clock selection lack this connection setting.
                    if (
                        value == "persistent"
                        and "persistent_clock" not in saved
                        and cfg.get("api_base") == self.gateway.get("api_base")
                    ):
                        changes["persistent_clock"] = self.persistent_clock
                else:
                    raise acp.RpcError(-32602, "Unknown Freehand configuration option.")
                # Model selections belong to this ACP session. The next session starts with the configured default.
                session._atomic_write_json(config_path, {**saved, **changes})
                agent.cfg.update(changes)
                ctl.suggestions.cancel()
                ctl.mine()

    def dispatch(self, method, params, rid):
        if self.initialized and method == "session/cancel" and isinstance(params.get("sessionId"), str):
            bridge = getattr(self.sessions.get(params["sessionId"]), "t3_steering", None)
            if bridge and bridge.handoff():
                return None
        if self.initialized and method in ("session/new", "session/load", "session/fork"):
            result = super().dispatch(method, params, rid)
            sid = params.get("sessionId") if method == "session/load" else result.get("sessionId")
            if not isinstance(sid, str) or not sid or sid not in self.sessions:
                return result
            _t3_tools(self.sessions[sid])
            ctl = getattr(self.sessions[sid], "ctl", None)
            if not hasattr(ctl, "agent") or not hasattr(ctl, "dir"):
                self._local_options = False
                return result
            if method == "session/new":
                _stable_transcript_path(ctl)
            if method == "session/fork":
                # The journal starts with a byte-for-byte copy of the parent's
                # events. Do not charge that prefix again in the T3 usage mirror.
                journal = ctl.dir / "log" / "journal.jsonl"
                parent = params.get("sessionId")
                source = (
                    journal.parents[2] / parent / "log/journal.jsonl"
                    if (isinstance(parent, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", parent))
                    else None
                )
                if source and journal.is_file() and source.is_file() and _copied_journal(source, journal):
                    st = journal.stat()
                    session._atomic_write_json(
                        journal.with_name("t3-fork-offset.json"), {"ino": st.st_ino, "offset": st.st_size}
                    )
            if result.get("models") or result.get("configOptions"):
                self._local_options = False
            if self._local_options:
                result = self._with_session_options(result, sid)
                # Restores and forks carry the old resolved limit. Re-resolve it like a new
                # session, in memory only; leave history, effort and other session options alone.
                cfg = ctl.agent.cfg
                if method in ("session/load", "session/fork") and cfg.get("gateway") == self.gateway:
                    options = {**cfg, "model_options": self.model_options}
                    window = session.model_changes(options, cfg["model"]).get("context_window")
                    if window:
                        cfg["context_window"] = window
            conv = self.sessions[sid]
            if method == "session/load":
                conv.resume_context = resume.context(ctl)
            conv.t3_context = Gauge(conv)
            conv.t3_context.publish()
            self._announce_commands[rid] = sid
            return result
        if self.initialized and method == "session/prompt":
            sid = params.get("sessionId")
            if isinstance(sid, str) and sid:
                conv = self.sessions.get(sid)
                if conv is not None and "prompt" in params:
                    if (
                        conv.ctl.fresh
                        and not conv.ctl.agent.items
                        and os.getenv("T3CODE_THREAD_ID")
                        and os.getenv("T3CODE_HOME")
                    ):
                        try:
                            params = {**params, "prompt": slim.shorten(params["prompt"])}
                        except (OSError, ValueError):
                            pass
                    expanded_blocks = self._expand_prompt_blocks(conv, params.get("prompt"))
                    if expanded_blocks is not params.get("prompt"):
                        params = {**params, "prompt": expanded_blocks}
            return super().dispatch(method, params, rid)
        if (
            not self._local_options
            or not self.initialized
            or method not in ("session/set_config_option", "session/set_model")
        ):
            return super().dispatch(method, params, rid)
        sid = acp.string(params, "sessionId")
        conv = self.sessions.get(sid)
        if conv is None:
            raise acp.RpcError(-32602, "Unknown Freehand session.")
        legacy = method == "session/set_model"
        option = "model" if legacy else acp.string(params, "configId")
        value = params.get("value") if option == "fastMode" else acp.string(params, "modelId" if legacy else "value")
        try:
            self._t3_change_selection(conv, option, value)
        except acp.SessionBusy:
            raise acp.RpcError(-32000, "This Freehand session is active in another process.") from None
        if option == "model":
            conv.t3_context.publish()
        options = self._t3_config_options(conv)
        if legacy:
            conv.update(sessionUpdate="config_option_update", configOptions=options)
            return {}
        return {"configOptions": options}


def status():
    features = (
        "fork",
        "models",
        "slash",
        "pstack_link",
        "stable_path",
        "cache_instructions",
        "resume",
        "steering",
        "next_prompt",
        "context",
        "silent_reply",
        "goal",
        "parallel_bash",
    )
    return {
        **dict.fromkeys(features, "native"),
        "slim": slim.status(),
        "cross_session_cache": "native" if cache._cache_salt() else "disabled",
        "responses_ws": "disabled" if os.getenv("FREEHAND_LOCAL_WS") == "0" else "native",
        "usage": usage.usage_mode(),
    }


def main():
    if sys.argv[1:] in (["--patch-status"], ["--status"]):
        print(json.dumps(status(), indent=2))
        return 0
    return acp.run(server_class=ModelServer)


if __name__ == "__main__":
    raise SystemExit(main())
