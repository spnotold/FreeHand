"""Regression coverage for event-driven usage, reloads and private prefix boundaries."""

import json
from types import SimpleNamespace

from freehand.runtime import agent, providers
from freehand.t3 import cache, resume, suggestions, usage


def test_usage_on_account_no_polling_no_duplicate(tmp_path, monkeypatch):
    home = tmp_path / "profile"
    directory = home / "sessions"
    mirror = home / "mirror"
    for key, value in {
        "FREEHAND_DIR": home,
        "SESSIONS_DIR": directory,
        "MIRROR_ROOT": mirror,
        "MIRROR_SESSIONS_DIR": mirror / "sessions",
        "STATE_PATH": home / "state",
        "LOCK_PATH": home / "lock",
    }.items():
        monkeypatch.setattr(usage, key, value)
    monkeypatch.setenv("T3CODE_HOME", str(tmp_path))
    data = tmp_path / "userdata"
    data.mkdir()
    settings = data / "settings.json"
    settings.write_text(
        json.dumps({"providerInstances": {"freehand-usage-mirror": {"enabled": True, "usageAccess": "allowed"}}})
    )
    a = agent.Agent(directory / "demo")
    a.t3 = True
    a._req = 1
    a.account({"model": "test", "status": "completed", "usage": {"input_tokens": 17, "output_tokens": 2}})
    out = mirror / "sessions/demo/updates.jsonl"
    assert len(out.read_text().splitlines()) == 1
    assert usage.sync("demo") == (0, 0)
    a._req += 1
    a.account({"model": "test", "status": "completed", "usage": {"input_tokens": 11, "output_tokens": 1}})
    assert len(out.read_text().splitlines()) == 2
    (data / "usage-scan-cache-v1.json").write_text(
        json.dumps({"sources": {"fh": {"dir": str(directory)}}, "files": {str(directory / "demo"): {}}})
    )
    assert usage.usage_mode() == "native"
    settings.write_text('{"providerInstances":{}}')
    assert usage.usage_mode() == "disabled"


def test_next_prompt_history_keeps_only_visible_content():
    turns = [
        {"type": "user", "text": "<context>meta</context>\n<user_request>hello</user_request>"},
        {"type": "tool_call", "text": "private"},
        {"type": "assistant", "text": "progress"},
        {"type": "assistant", "text": "done"},
    ]
    assert [v["text"] for v in suggestions.public_history(turns)] == ["hello", "done"]


def test_reload_deduplicates_only_identical_wrappers():
    refresh = resume.REFRESH + "ready\n<mcp_servers>\n- t3-code\n</mcp_servers>\n</context>"

    def blocks(question):
        return [
            resume.START + "Default" + resume.BEGIN + question + "\n</user_request>",
            resume.RUNTIME + "\n</runtime_info>\n\n<pull_request_linking>\ntest\n</pull_request_linking>",
        ]

    def message(question):
        text = refresh + "\n\n" + "\n\n".join(blocks(question))
        return providers.Responses().user([{"type": "input_text", "text": text}])

    a = SimpleNamespace(provider=providers.Responses(), items=[message("old"), message("new")])
    resume.deduplicate(a, refresh, blocks("new"))
    assert resume.user_text(a.items[-1]) == refresh + "\n\nnew"
    assert a.items[0] == message("old")
    # Noncanonical input must not be rewritten even when repeated exactly.
    unknown = message("old")
    unknown["content"][0]["text"] = resume.user_text(unknown).replace("linking>\n", "linking>")
    assert resume.parse(resume.user_text(unknown)) is None
    changed = message("old")
    changed["content"][0]["text"] = resume.user_text(changed).replace("Default", "Plan")
    a.items = [changed, message("new")]
    resume.deduplicate(a, refresh, blocks("new"))
    assert a.items[-1] == message("new")


def test_cache_key_is_scoped_to_prefix_and_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "_cache_salt", lambda: b"x" * 32)
    cfg = {"workdir": str(tmp_path), "auth": "api_key", "api_key_env": "FREEHAND_CLIPROXY_API_KEY"}
    a = SimpleNamespace(provider=providers.Responses(), cfg=cfg, meta={"session_id": "one"})

    def body(question):
        text = (
            "<context>\nshared\n</context>\n\n<t3_code_instructions>rules</t3_code_instructions>\n\n"
            "<user_request>\n" + question + "\n</user_request>\n\n<runtime_info>test</runtime_info>\n\n"
            "<pull_request_linking>test</pull_request_linking>"
        )
        items = [a.provider.note("rules"), a.provider.user([{"type": "input_text", "text": text}])]
        return cache._cross_body(a, {"model": "test", "input": items, "store": False, "prompt_cache_key": "one"})

    x, y = body("first question"), body("second question")
    assert x["prompt_cache_key"] == y["prompt_cache_key"] != "one"
    assert "first question" not in str(y)
    cfg["workdir"] = str(tmp_path / "other")
    assert x["prompt_cache_key"] != body("first question")["prompt_cache_key"]
