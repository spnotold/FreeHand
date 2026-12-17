"""Recognize only exact T3 wrapper duplicates after session/load. No version polling."""

REFRESH = "<context>\nMCP connections have been refreshed for this session. "
START = "<t3_code_instructions>\n## T3 Code interaction mode: "
BEGIN = "\n</t3_code_instructions>\n\n<user_request>\n"
END = "\n</user_request>\n\n"
RUNTIME = "<runtime_info>In case you're asked: you are running in T3 Code through the acpRegistry harness"
TAGS = ("context", "mcp_servers", "t3_code_instructions", "user_request", "runtime_info", "pull_request_linking")
MARKERS = ("<t3_code_instructions>", "<runtime_info>", "<pull_request_linking>")


def mcp(context):
    if not context.startswith("<context>\n") or not context.endswith("</mcp_servers>\n</context>"):
        return None
    note = context.partition("<mcp_servers>")[2]
    return note if "\n- t3-code\n" in note else None


def parse(text):
    # No nested wrappers (including quoted examples), unknown suffixes or ambiguous splits.
    if not text.startswith("<context>\n") or len(text) > 256000:
        return None
    if any(text.count("<" + t + ">") != 1 or text.count("</" + t + ">") != 1 for t in TAGS):
        return None
    ctx, sep, tail = text.partition("</context>\n\n")
    note = mcp(ctx + "</context>")
    if not (sep and note and tail.startswith(START)):
        return None
    header, sep, payload = tail.partition(BEGIN)
    body, stop, suffix = payload.partition(END)
    if not (
        sep
        and stop
        and body.strip()
        and suffix.startswith(RUNTIME)
        and "\n\n<pull_request_linking>\n" in suffix
        and suffix.endswith("</pull_request_linking>")
    ):
        return None
    return (note, header, suffix), body


def user_text(item):
    if item.get("role") != "user" or item.get("type") not in (None, "message"):
        return None
    parts = item.get("content")
    if isinstance(parts, str):
        return parts
    if not isinstance(parts, list) or not parts or parts[0].get("type") != "input_text":
        return ""
    if any(v.get("type") != "input_image" for v in parts[1:]):
        return ""
    return parts[0].get("text") or ""


def prior(items):
    # Stop at the LATEST instruction-bearing message even when it differs or is partial.
    # Never treat text inside a summary, quotation, assistant reply or tool output as instructions.
    for item in reversed(items):
        t = user_text(item)
        if t is None:
            continue
        if not t or t.startswith(("<summary>", "<conversation>")):
            return None
        if any(marker in t for marker in MARKERS):
            hit = parse(t)
            return hit[0] if hit else None
    return None


def classify(items, refresh, texts):
    if not refresh.startswith(REFRESH) or not mcp(refresh) or not items or any(not isinstance(t, str) for t in texts):
        return "pass", None
    message = refresh + "\n\n" + "\n\n".join(texts)
    if user_text(items[-1]) != message:
        return "pass", None
    previous = prior(items[:-1])
    if not previous or previous[0] != mcp(refresh):
        return "pass", None
    if (
        len(texts) == 1
        and texts[0].strip()
        and not texts[0].lstrip().startswith(("/", "<"))
        and not any(k in texts[0] for k in MARKERS)
    ):
        return "bare", None  # observation for retirement only; never alters ordinary messages
    if not (
        len(texts) == 2
        and texts[0].startswith(START)
        and texts[0].endswith("\n</user_request>")
        and texts[1].startswith(RUNTIME)
    ):
        return "pass", None
    parsed = parse(message)
    if not parsed or parsed[0] != previous or parsed[0][2] != texts[1]:
        return "pass", None
    return "duplicate", refresh + "\n\n" + parsed[1]


def context(ctl):
    refresh = ctl.mcp_refresh
    if not ctl.fresh and refresh and refresh.startswith(REFRESH) and mcp(refresh):
        return (refresh, ctl.agent.cfg.get("model"), ctl.agent.cfg.get("reasoning_effort"))
    return None


def prepare(conv, blocks, initial):
    ctl, agent = conv.ctl, conv.ctl.agent
    if (
        initial
        and not conv.active
        and not ctl.busy
        and initial == context(ctl)
        and agent.provider.name == "openai-responses"
        and isinstance(blocks, list)
        and all(isinstance(b, dict) and b.get("type") in ("text", "image") for b in blocks)
    ):
        texts = [b.get("text") for b in blocks if b["type"] == "text"]
        if len(texts) in (1, 2):
            agent.resume_input = initial[0], texts


def deduplicate(agent, refresh, texts):
    # Under the session lock, after any compaction and before the first normal request only.
    try:
        if agent.provider.name != "openai-responses":
            return
        _, shorter = classify(agent.items, refresh, texts)
        if shorter is not None:
            last = agent.items[-1]
            parts = last["content"]
            agent.items[-1] = {**last, "content": [{**parts[0], "text": shorter}, *parts[1:]]}
    except (IndexError, KeyError, TypeError, ValueError, AttributeError):
        pass  # An unfamiliar format must never block the user's request.
