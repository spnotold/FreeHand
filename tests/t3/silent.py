"""Offline T3/Freehand regression."""

import json
import os
import tempfile
from pathlib import Path


def quote(comment, text="quoted answer"):
    data = [{"id": "assistant-quote-1", "citation": {"text": text, "comment": comment}}]
    return (
        "[assistant-quote-1]\n\n<assistant_citations>\nSource material:\n"
        + json.dumps(data, ensure_ascii=False)
        + "\n</assistant_citations>"
    )


def run(home):
    fh = home / ".freehand"
    fh.mkdir()
    os.environ.clear()
    os.environ.update(HOME=str(home), PATH="/usr/bin:/bin", FREEHAND_HOME=str(fh), OFFLINE_KEY="test")
    from freehand.runtime.providers import silent_final as check
    from freehand.t3.server import ModelServer

    msg = {
        "type": "message",
        "role": "assistant",
        "phase": "final_answer",
        "status": "completed",
        "content": [{"type": "output_text", "text": ""}],
    }
    complete = {"status": "completed", "output": [msg]}
    assert check(complete) and check(dict(complete, output=[{"type": "reasoning"}, msg]))
    for change in (
        {"status": "failed"},
        {"error": {"code": "failed"}},
        {"status": "incomplete"},
        {"_steered": ["message"]},
        {"output": []},
        {"output": [{"type": "reasoning"}]},
        {"output": [{"type": "function_call"}, msg]},
        {"output": [msg, msg]},
    ):
        assert not check(dict(complete, **change))
    for change in (
        {"phase": None},
        {"phase": "commentary"},
        {"status": "incomplete"},
        {"role": "user"},
        {"content": []},
        {"content": [{"type": "output_text"}]},
        {"content": [{"type": "output_text", "text": " "}]},
        {"content": [{"type": "refusal"}]},
    ):
        assert not check(dict(complete, output=[dict(msg, **change)]))
    out = []
    server = ModelServer(
        out.append,
        {
            "api_base": "http://127.0.0.1:1/v1",
            "api_key_env": "OFFLINE_KEY",
            "model": "gpt-6.3-astra",
            "reasoning_effort": "high",
            "next_question": False,
        },
    )

    def rpc(method, **params):
        out.clear()
        server.receive(json.dumps({"id": 1, "jsonrpc": "2.0", "method": method, "params": params}).encode())
        if method == "session/prompt":
            server.sessions[sid].finished.join(8)
        (reply,) = [v for v in out if v.get("id") == 1]
        return reply

    calls = []

    def answer():
        calls.append(1)
        msg = {
            "type": "message",
            "role": "assistant",
            "phase": "final_answer",
            "status": "completed",
            "content": [{"type": "output_text", "text": response}],
        }
        return {
            "status": "completed",
            "output": [msg] if response is not None else [],
            "usage": {"input_tokens": 50, "output_tokens": 1},
        }

    def prompt(text):
        calls.clear()
        return rpc("session/prompt", sessionId=sid, prompt=[{"type": "text", "text": text}])

    try:
        rpc("initialize", protocolVersion=1, clientCapabilities={})
        setup = {"cwd": str(home), "mcpServers": []}
        sid = rpc("session/new", **setup)["result"]["sessionId"]
        agent = server.sessions[sid].ctl.agent
        agent.call_model = answer
        response = ""
        message = quote("请记下这条说明，不必回复。")
        assert prompt(message)["result"]["stopReason"] == "end_turn" and len(calls) == 1
        assert "agent_message_chunk" not in str(out) and "Retrying" not in str(out)
        assert agent.meta["status"] == "idle" and agent.items[-1]["role"] == "user"
        rpc("session/load", sessionId=sid, **setup)
        agent = server.sessions[sid].ctl.agent
        assert message in agent.items[-1]["content"][0]["text"]
        agent.call_model = answer
        response = "ok"
        assert prompt("继续")["result"]["stopReason"] == "end_turn" and len(calls) == 1
        print("PASS quoted instruction: silent end_turn, one call, no text, persisted and resumed normally")
        response = ""
        for note in ("了解就好，等我下一条再说。", "Garde ça pour la suite.", "📝"):
            assert prompt(note)["result"]["stopReason"] == "end_turn" and len(calls) == 1
        response = "  "
        assert "error" in prompt("不用回复") and len(calls) == 3
        assert str(out).count("Retrying") == 2
        response = None
        assert "error" in prompt("不用回复") and len(calls) == 3
        print("PASS language independent; whitespace and missing output still retry and fail")
    finally:
        server.close()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        run(Path(directory))
