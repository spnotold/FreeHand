"""Cache immutable prefixes only, never the user question or tool results across sessions."""

import hashlib
import json
import os
import uuid

from freehand.runtime import auth, providers


def _cache_salt():
    path = auth.home() / ".t3-cross-cache.salt"
    try:
        st = path.lstat()
        if (
            path.is_symlink()
            or not path.is_file()
            or st.st_uid != os.getuid()
            or st.st_mode & 0o077
            or st.st_size != 32
        ):
            return None
        salt = path.read_bytes()
        return salt if len(salt) == 32 else None
    except OSError:
        return None


def _cross_body(agent, data):
    # The caller already restricts this to local Astra full-history requests.
    cfg, items = agent.cfg, data["input"]
    cwd = cfg.get("workdir")
    if (
        not cwd
        or not os.path.isabs(cwd)
        or cfg.get("auth") != "api_key"
        or cfg.get("api_key_env") != "FREEHAND_CLIPROXY_API_KEY"
        or cfg.get("mid_turn_steering") in (True, "on")
        or data.get("store") is not False
        or data.get("conversation") is not None
        or data.get("previous_response_id") is not None
        or data.get("prompt_cache_key") != agent.meta.get("session_id")
        or len(items) < 2
        or items[0].get("role") != "developer"
    ):
        return data
    first = items[1]
    parts = first.get("content")
    if (
        first.get("type") != "message"
        or first.get("role") != "user"
        or set(first) != {"type", "role", "content"}
        or not isinstance(parts, list)
        or len(parts) != 1
        or parts[0].get("type") != "input_text"
        or set(parts[0]) != {"text", "type"}
    ):
        return data
    text = parts[0]["text"]
    cut = "</t3_code_instructions>\n\n<user_request>\n"
    if (
        not text.startswith("<context>\n")
        or not text.endswith("</pull_request_linking>")
        or text.count("</context>\n\n<t3_code_instructions>") != 1
        or text.count(cut) != 1
        or text.count("<user_request>") != 1
        or text.count("</user_request>") != 1
        or "\n</user_request>\n\n<runtime_info>" not in text
    ):
        return data
    salt = _cache_salt()
    if not salt:
        return data
    pos = text.index("<user_request>")
    if not (text.index("</context>") < text.index(cut) < pos < text.index("</user_request>")):
        return data
    prefix = agent.provider.user([{**parts[0], "text": text[:pos]}])
    question = agent.provider.user([{**parts[0], "text": text[pos:]}])
    # Never include the question, assistant messages or tool results in the key.
    scope = [
        "t3-fh-v1",
        os.path.realpath(cwd),
        cfg.get("connection_id"),
        data["model"],
        data.get("service_tier"),
        data.get("reasoning"),
        data.get("tools"),
        data.get("parallel_tool_calls"),
        items[0],
        prefix,
    ]
    digest = hashlib.blake2b(json.dumps(scope, sort_keys=True).encode(), key=salt, digest_size=16)
    return {
        **data,
        "prompt_cache_key": uuid.UUID(bytes=digest.digest(), version=4).hex,
        "input": [items[0], prefix, question, *items[2:]],
    }


def cache_instructions(agent, data):
    provider = agent.provider
    if (
        type(provider) is providers.Responses
        and '"$FREEHAND_SESSION/transcript.json"' in agent.prompt
        and data.get("model") == "gpt-6.3-astra"
        and str(agent.cfg.get("api_base", "")).rstrip("/") == "http://127.0.0.1:8317/v1"
        and agent.cfg.get("reasoning_effort") != "persistent"
        and data.get("prompt_cache_key")
        and data.get("instructions") == agent.prompt
        and isinstance(data.get("input"), list)
        and data["input"]
        and data["input"][0] != provider.note(agent.prompt)
        and not data.get("previous_response_id")
    ):
        data["input"] = [provider.note(agent.prompt), *data["input"]]
        data["instructions"] = ""
        try:
            return _cross_body(agent, data)
        except (AttributeError, IndexError, KeyError, OSError, TypeError, ValueError, RuntimeError):
            pass
    return data
