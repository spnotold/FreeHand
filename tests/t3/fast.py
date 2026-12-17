"""Offline ACP regression."""

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

MODEL = "gpt-6.3-astra"
OTHER = "stepthesis/step-5"


def check(home):
    os.environ.clear()
    fh = home / ".freehand"
    fh.mkdir()
    os.environ.update(HOME=str(home), FREEHAND_HOME=str(fh), PATH="/usr/bin:/bin", OFFLINE_KEY="fixture")
    gateway = {"api_base": "http://127.0.0.1:1/v1", "api_key_env": "OFFLINE_KEY"}
    models = {m: {"name": m, "efforts": ["low", "high"]} for m in [MODEL, OTHER]}
    settings = {
        "model": MODEL,
        "gateway": gateway,
        "session_titles": "off",
        "acp_default_model": MODEL,
        "acp_models": models,
        "model_options": {m: {"reasoning_effort": "high"} for m in models},
    }
    (fh / "config.json").write_text(json.dumps(settings))
    from freehand.t3.server import ModelServer

    catalog = {"models": [{"slug": MODEL, "service_tiers": [{"id": "priority"}]}, {"slug": OTHER}]}
    out = []
    with patch("freehand.runtime.auth.get_json", return_value=catalog):
        server = ModelServer(out.append)

    def rpc(method, error=None, **params):
        out.clear()
        server.receive(json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).encode())
        (reply,) = [r for r in out if r.get("id") == 1]
        if error:
            assert reply["error"]["code"] == error, reply
            return
        assert "result" in reply, reply
        return reply["result"]

    def fast(result):
        for opt in result["configOptions"]:
            if opt["id"] == "fastMode":
                assert opt["category"] == "model_config" and opt["type"] == "boolean"
                return opt["currentValue"]
        return None

    def set_option(value, option="fastMode", error=None):
        return rpc("session/set_config_option", sessionId=sid, configId=option, value=value, error=error)

    def body():
        agent = server.sessions[sid].ctl.agent
        return agent.provider.body(agent, False)

    setup = {"cwd": str(home), "mcpServers": []}
    try:
        rpc("initialize", protocolVersion=1, clientCapabilities={})
        first = rpc("session/new", **setup)
        sid = first["sessionId"]
        assert fast(first) is False and "service_tier" not in body()
        for value in ("true", 1, None):
            set_option(value, error=-32602)
        assert fast(set_option(True)) is True and body()["service_tier"] == "priority"
        assert fast(set_option("low", "reasoning_effort")) is True
        assert fast(rpc("session/load", sessionId=sid, **setup)) is True
        assert body()["reasoning"]["effort"] == "low" and body()["service_tier"] == "priority"
        assert fast(rpc("session/new", **setup)) is False
        assert fast(set_option(False)) is False and "service_tier" not in body()
        assert fast(rpc("session/load", sessionId=sid, **setup)) is False
        assert fast(set_option(True)) is True
        assert fast(set_option(OTHER, "model")) is None and "service_tier" not in body()
        set_option(True, error=-32602)
        assert fast(set_option(MODEL, "model")) is False
        assert json.loads((fh / "config.json").read_text()) == settings
        print("PASS ACP Fast default/on/off, body, reload, isolation, model/effort switch, invalid values")
    finally:
        server.close()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp))
