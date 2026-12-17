"""Slim known T3 prefixes only. No storage of incoming prompts or user metadata."""

import hashlib

from freehand.runtime import auth

ROOT = auth.home() / "t3-slim"
GUIDES = ROOT.parent / "t3-guides"
END = "\n</t3_code_instructions>\n\n<user_request>\n"
HASHES = (
    "07bb3af702c2c77a4d833eec860c7345bd1c4c72a35112c51c287bf6b9371fdb",
    "5efcb3ee6633b94dfdd3f2c70acc8568f63ffecc25e1aef229b394c1ab87b6e3",
)


def profiles():
    desktop = (ROOT / "desktop.txt").read_text(encoding="utf-8")
    devices = desktop.index("## T3 Code devices")
    orchestration = desktop.index("## T3 Code orchestration")
    agents = desktop.index("- Subagents:")
    threads = desktop.index("- `t3_thread_launch`")
    login = desktop.index("- A login, token")
    fallback = desktop.index("ACP fallback:")
    notes = {"agents": desktop[agents:threads], "threads": desktop[threads:login], "fallback": desktop[fallback:]}
    for idx, original in enumerate((desktop, desktop[:devices] + desktop[orchestration:])):
        digest = hashlib.sha256(original.encode()).hexdigest()
        if digest != HASHES[idx]:
            raise ValueError("Unrecognized T3 template")
        docs = dict(notes)
        pointer = (
            "Before the relevant action read the matching file in ~/.freehand/t3-guides/"
            + digest[:12]
            + "/ : subagents/delegation agents.md; threads, handoffs, "
            "linked machines or thread links threads.md; missing T3 tools fallback.md."
        )
        if idx == 0:
            docs["devices"] = desktop[devices:orchestration]
            pointer += " Before any simulator/emulator action read devices.md; use T3 device tools."
        compact = (
            desktop[:devices] + desktop[orchestration:agents] + pointer + "\n\n" + desktop[login:fallback].rstrip()
        )
        yield original, compact, GUIDES / digest[:12], docs


try:
    PROFILES = tuple(profiles())
except (OSError, ValueError):
    PROFILES = ()  # No matching client template or guide data in this profile.


def intact(directory, docs):
    if directory.parent.is_symlink() or directory.is_symlink():
        return False
    for name, expected in docs.items():
        path = directory / (name + ".md")
        if path.is_symlink() or not path.is_file() or path.read_bytes() != expected.encode():
            return False
    return True


def status():
    if (ROOT / "disabled").exists():
        return "disabled"
    try:
        if PROFILES and all(intact(folder, docs) for _, _, folder, docs in PROFILES):
            return "native"
    except OSError:
        pass
    return "missing-guides"


def shorten(blocks):
    if not isinstance(blocks, list) or not blocks or not isinstance(blocks[0], dict):
        return blocks
    first = blocks[0]
    text = first.get("text")
    if first.get("type") != "text" or not isinstance(text, str) or (ROOT / "disabled").exists():
        return blocks
    for original, compact, directory, docs in PROFILES:
        if not text.startswith(original + END):
            continue
        if text.count("<user_request>") != 1 or text.count("</user_request>") != 1:
            return blocks
        if not intact(directory, docs):
            return blocks
        return [{**first, "text": compact + text[len(original) :]}, *blocks[1:]]
    return blocks
