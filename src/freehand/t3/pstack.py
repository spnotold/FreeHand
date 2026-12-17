"""Install manual-only Freehand skills from the user's pstack plugin. No slash command files."""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

from freehand import session, usercommands

HOME = Path.home()
FREEHAND_HOME = Path(os.environ.get("FREEHAND_HOME") or HOME / ".freehand")
SKILLS_DIR = FREEHAND_HOME / "skills"
PSTACK_LINK = FREEHAND_HOME / "pstack"
ADAPTER_FILE = FREEHAND_HOME / "pstack-freehand.md"
INSTALLED_PLUGINS = HOME / ".claude" / "plugins" / "installed_plugins.json"
PLUGIN = "pstack@cursor-plugins"
MANAGED_MARKER = "managed-by: freehand-pstack-sync"
MARKETPLACES = INSTALLED_PLUGINS.with_name("known_marketplaces.json")
CLAUDE = HOME / ".local/bin/claude"
# Cache lifetime, not a schedule. No invocation means no network work.
FRESH_FOR = 12 * 3600


def resolve_pstack_root() -> Path:
    # Claude keeps old versions around. Only its active user install is authoritative.
    data = json.loads(INSTALLED_PLUGINS.read_text(encoding="utf-8"))
    for entry in data.get("plugins", {}).get(PLUGIN, []):
        if entry.get("scope") == "user" and entry.get("installPath"):
            root = Path(entry["installPath"]).resolve()
            if (root / "skills").is_dir():
                return root
    raise FileNotFoundError(f"No installed user copy of {PLUGIN}")


def reconcile() -> None:
    """Adopt an already installed release, even if the old directory still exists."""
    if not managed(SKILLS_DIR / "pstack/SKILL.md") or not INSTALLED_PLUGINS.is_file():
        return
    if PSTACK_LINK.resolve() != resolve_pstack_root():
        sync(only_changed=True)


def refresh_due() -> bool:
    # Share Claude's marketplace cache and respect the user's marketplace switch.
    market = json.loads(MARKETPLACES.read_text(encoding="utf-8"))["cursor-plugins"]
    if market.get("source", {}).get("repo") != "cursor/plugins":
        return False
    last = datetime.fromisoformat(market["lastUpdated"]).timestamp()
    if time.time() - last < FRESH_FOR:
        return False
    settings_file = HOME / ".claude/settings.json"
    settings = json.loads(settings_file.read_text(encoding="utf-8")) if settings_file.is_file() else {}
    extra = settings.get("extraKnownMarketplaces", {}).get("cursor-plugins", {})
    env = {**os.environ, **settings.get("env", {})}
    if env.get("FORCE_AUTOUPDATE_PLUGINS") != "1" and any(
        env.get(key) == "1"
        for key in ("DISABLE_AUTOUPDATER", "DISABLE_UPDATES", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC")
    ):
        return False
    return (
        extra.get("autoUpdate", market.get("autoUpdate")) is True
        and settings.get("enabledPlugins", {}).get(PLUGIN, True) is not False
    )


def _refresh() -> None:
    # Only one T3 conversation needs to refresh. Cache failures briefly if offline.
    try:
        lock = FREEHAND_HOME / ".pstack-refresh.lock"
        with lock.open("a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            stat = os.fstat(f.fileno())
            if stat.st_size and time.time() - stat.st_mtime < 900:
                return
            if not refresh_due():
                return
            f.truncate(0)
            f.write("checking\n")
            f.flush()
            result = subprocess.run(
                [str(CLAUDE), "plugin", "update", PLUGIN, "--scope", "user", "--json"],
                cwd=HOME,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env={**os.environ, "CLAUDE_CODE_PLUGIN_PREFER_HTTPS": "1", "GIT_TERMINAL_PROMPT": "0"},
                timeout=60,
                check=False,
            )
            f.truncate(0)
            f.write("ok\n" if result.returncode == 0 else "failed\n")
            # Do not replace the files used by this turn. Reconcile at the next
            # session/menu or explicit skill mention, after the install commits.
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired):
        pass  # Contention or no network: the installed release remains usable.


def on_use(cwd: Path, project: bool, names: list[str]) -> None:
    if not CLAUDE.is_file() or not names or not MARKETPLACES.is_file() or not refresh_due():
        return
    # A project override with the same name is not a use of our pstack install.
    for cmd in usercommands.available(cwd, project=project):
        if cmd["name"] in names and cmd["kind"] == "skill":
            file = Path(cmd["path"])
            if file.parent.parent == SKILLS_DIR and managed(file):
                threading.Thread(target=_refresh, name="pstack-update", daemon=True).start()
                return


def update_symlink(link: Path, target: Path) -> None:
    if link.is_symlink() and link.resolve() == target:
        return
    tmp = link.with_name(f".{link.name}.tmp.{os.getpid()}")
    try:
        if tmp.exists() or tmp.is_symlink():
            tmp.unlink()
        os.symlink(target, tmp)
        os.replace(tmp, link)
    finally:
        if tmp.exists() or tmp.is_symlink():
            tmp.unlink()


def clean_description(raw: str) -> str:
    text = " ".join(raw.split())
    text = text.replace('\\"', '"').replace("\\'", "'")
    if len(text) > 185:
        text = text[:182].rstrip() + "..."
    return text


def render(name: str, summary: str, body: str) -> str:
    return (
        f"---\nname: {name}\ndescription: >-\n  [pstack] {summary}\n"
        f"disable-model-invocation: true\n{MANAGED_MARKER}\n---\n\n"
        f"In Freehand, read `{ADAPTER_FILE}` once per session and apply its tool, model and subagent mappings.\n\n"
        f"{body.strip()}\n"
    )


def render_source(source: Path) -> str:
    name = source.parent.name
    text = source.read_text(encoding="utf-8")
    meta = session.front_matter(text)
    if not text.startswith("---\n") or "\n---\n" not in text:
        raise ValueError(f"Missing skill header: {source}")
    body = text.split("\n---\n", 1)[1].strip()
    if not body:
        raise ValueError(f"Empty skill: {source}")
    summary = clean_description(meta.get("description") or name)
    # Keep relative links (including unlisted principle leaves) in the plugin's tree.
    origin = PSTACK_LINK / "skills" / name / "SKILL.md"
    return render(
        name, summary, f"For relative links, sibling skills and scripts, use `{origin}` as the source file.\n\n{body}"
    )


def render_shortcut() -> str:
    base = PSTACK_LINK / "skills"
    return render(
        "pstack",
        "Shortcut: run /poteto-mode with a task, or /poteto-help when given no task.",
        "# pstack\n\nUse the user's text after the skill name as the request.\n\n"
        f"- With a task, read `{base / 'poteto-mode/SKILL.md'}` in full and follow it.\n"
        f"- With no task, read `{base / 'poteto-help/SKILL.md'}` and help the user pick a skill.",
    )


def managed(file: Path) -> bool:
    return (
        not file.parent.is_symlink()
        and not file.is_symlink()
        and file.is_file()
        and session.front_matter(file.read_text(encoding="utf-8")).get("managed-by") == "freehand-pstack-sync"
    )


def sync(dest: Path = SKILLS_DIR, *, only_changed: bool = False) -> int:
    with (FREEHAND_HOME / ".pstack-sync.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        root = resolve_pstack_root()
        if only_changed and PSTACK_LINK.resolve() == root:
            return 0
        return _install(root, dest)


def _install(root: Path, dest: Path) -> int:
    sources = {
        p.parent.name: p
        for p in sorted((root / "skills").glob("*/SKILL.md"))
        if not p.parent.name.startswith("principle-") and usercommands.NAME.fullmatch(p.parent.name)
    }
    if not {"poteto-help", "poteto-mode"} <= sources.keys() or not ADAPTER_FILE.is_file():
        raise ValueError("Incomplete pstack installation or missing Freehand mappings")
    docs = {name: render_source(path) for name, path in sources.items()}
    docs["pstack"] = render_shortcut()
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name in docs:
        file = dest / name / "SKILL.md"
        if file.parent.is_symlink() or file.is_symlink() or (file.exists() and not managed(file)):
            raise FileExistsError(f"Not a managed pstack skill: {file}")
    for name, doc in docs.items():
        folder = dest / name
        folder.mkdir(mode=0o700, exist_ok=True)
        file = folder / "SKILL.md"
        if not file.exists() or file.read_text(encoding="utf-8") != doc:
            tmp = folder / f".SKILL.md.{os.getpid()}"
            try:
                with tmp.open("x", encoding="utf-8") as out:
                    os.fchmod(out.fileno(), 0o600)
                    out.write(doc)
                os.replace(tmp, file)
            finally:
                tmp.unlink(missing_ok=True)
        if name in sources:
            for resource in sources[name].parent.iterdir():
                if resource.name == "SKILL.md" or resource.name.startswith("."):
                    continue
                target = folder / resource.name
                if not target.exists() and not target.is_symlink():
                    target.symlink_to(PSTACK_LINK / "skills" / name / resource.name)
    for file in dest.glob("*/SKILL.md"):
        if file.parent.name not in docs and managed(file):
            file.unlink()  # Leave any files the user added alone.
    # Change the version pointer last, so an interrupted install is retried.
    update_symlink(PSTACK_LINK, root)
    return len(docs)


if __name__ == "__main__":
    print(f"Synced {sync()} manual pstack skills to {SKILLS_DIR}")
