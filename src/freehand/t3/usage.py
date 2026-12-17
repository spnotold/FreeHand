"""Mirror Freehand per-call token usage into an isolated Grok-format directory for T3 Code Usage."""

from __future__ import annotations

import fcntl
import json
import mmap
import os
import sys
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

FREEHAND_DIR = Path(os.environ.get("FREEHAND_HOME") or Path.home() / ".freehand")
SESSIONS_DIR = FREEHAND_DIR / "sessions"
MIRROR_ROOT = FREEHAND_DIR / "t3-usage-mirror"
MIRROR_SESSIONS_DIR = MIRROR_ROOT / "sessions"
STATE_PATH = FREEHAND_DIR / "t3-usage-sync-state.json"
LOCK_PATH = FREEHAND_DIR / "t3-usage-sync.lock"
STATE_VERSION = 2


def _resolve_model(ev: dict[str, Any], fallback_model: str | None) -> str:
    for candidate in (ev.get("request_model"), ev.get("model"), fallback_model):
        if isinstance(candidate, str):
            cleaned = candidate.strip()
            if cleaned and cleaned != "model":
                return cleaned
    return "unknown"


def _session_config_model(sdir: Path) -> str | None:
    try:
        cfg = json.loads((sdir / "config.json").read_text(encoding="utf-8"))
        m = cfg.get("model")
        return m.strip() if isinstance(m, str) and m.strip() else None
    except (OSError, ValueError):
        return None


def _build_usage_line(sid: str, seq: int, ev: dict[str, Any], fallback_model: str | None) -> str | None:
    if ev.get("kind") != "model_call":
        return None
    ts = ev.get("ts")
    if not isinstance(ts, (int, float)) or ts <= 0:
        return None
    ts_ms = round(float(ts) * 1000)

    inp = max(0, int(ev.get("input_tokens") or 0))
    cached = max(0, int(ev.get("cached_tokens") or 0))
    written = max(0, int(ev.get("cache_write_tokens") or 0))
    # Grok format treats inputTokens as inclusive of cachedReadTokens and cacheCreationTokens,
    # matching Freehand's journal.jsonl convention.
    inclusive_in = max(inp, cached + written)
    out = max(0, int(ev.get("output_tokens") or 0))
    reasoning = min(out, max(0, int(ev.get("reasoning_tokens") or 0)))

    if inclusive_in + out == 0:
        return None

    turn = ev.get("turn")
    req = ev.get("request")
    prompt_id = f"c{seq}:t{turn if turn is not None else 0}:r{req if req is not None else seq}"
    model = _resolve_model(ev, fallback_model)

    totals = {
        "inputTokens": inclusive_in,
        "cachedReadTokens": cached,
        "cacheCreationTokens": written,
        "outputTokens": out,
        "reasoningTokens": reasoning,
    }
    record = {
        "timestamp": ts_ms,
        "params": {
            "sessionId": f"freehand:{sid}",
            "_meta": {"agentTimestampMs": ts_ms},
            "update": {
                "sessionUpdate": "turn_completed",
                "prompt_id": prompt_id,
                "usage": {
                    **totals,
                    "modelUsage": {
                        model: totals,
                    },
                },
            },
        },
    }
    return json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"


def _read_complete_lines(path: Path, start_offset: int) -> tuple[list[bytes], int]:
    lines: list[bytes] = []
    offset = start_offset
    with open(path, "rb") as f:
        f.seek(start_offset)
        while True:
            raw = f.readline()
            if not raw:
                break
            if not raw.endswith(b"\n"):
                break
            lines.append(raw)
            offset += len(raw)
    return lines, offset


def _atomic_write_bytes(path: Path, data: bytes, mtime_ns: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
        if mtime_ns is not None:
            os.utime(tmp_path, ns=(mtime_ns, mtime_ns))
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _load_state() -> dict[str, Any]:
    try:
        raw = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and raw.get("version") == STATE_VERSION and isinstance(raw.get("sessions"), dict):
            return raw
    except (OSError, ValueError):
        pass
    return {"version": STATE_VERSION, "sessions": {}}


def _save_state(state: dict[str, Any]) -> None:
    payload = json.dumps(state, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
    _atomic_write_bytes(STATE_PATH, payload)


def _sync_session(sdir: Path, sessions_state: dict[str, Any]) -> tuple[bool, int]:
    sid = sdir.name
    jf = sdir / "log" / "journal.jsonl"
    if not jf.is_file():
        return False, 0

    try:
        st = jf.stat()
    except OSError:
        return False, 0

    # Native ACP forks copy the parent journal. A marker survives full mirror
    # rebuilds and nested forks. Ignore it if the journal was replaced/truncated.
    inherited = 0
    marker = jf.with_name("t3-fork-offset.json")
    if marker.is_file():
        try:
            data = json.loads(marker.read_text(encoding="utf-8"))
            if (
                isinstance(data, dict)
                and data.get("ino") == st.st_ino
                and type(data.get("offset")) is int
                and 0 <= data["offset"] <= st.st_size
            ):
                inherited = data["offset"]
        except (OSError, ValueError):
            pass

    out_path = MIRROR_SESSIONS_DIR / sid / "updates.jsonl"
    prev = sessions_state.get(sid)
    if isinstance(prev, dict) and prev.get("inherited", 0) != inherited:
        # A timer may have read the new journal before the ACP fork returned.
        prev = None
    out_exists = out_path.is_file()
    out_size = out_path.stat().st_size if out_exists else 0

    if (
        isinstance(prev, dict)
        and prev.get("ino") == st.st_ino
        and prev.get("size") == st.st_size
        and prev.get("mtime_ns") == st.st_mtime_ns
        and prev.get("out_size") == out_size
    ):
        return False, 0

    can_append = (
        isinstance(prev, dict)
        and prev.get("ino") == st.st_ino
        and isinstance(prev.get("offset"), int)
        and 0 <= prev["offset"] <= st.st_size
        and isinstance(prev.get("seq"), int)
        and prev.get("out_size") == out_size
        and (out_exists or out_size == 0)
    )

    fallback_model = _session_config_model(sdir)

    if can_append:
        start_offset = int(prev["offset"])
        seq = int(prev["seq"])
        raw_lines, new_offset = _read_complete_lines(jf, start_offset)
        new_out_lines: list[str] = []
        for raw in raw_lines:
            try:
                ev = json.loads(raw.decode("utf-8", errors="replace"))
            except ValueError:
                continue
            if ev.get("kind") == "model_call":
                seq += 1
                line = _build_usage_line(sid, seq, ev, fallback_model)
                if line is not None:
                    new_out_lines.append(line)

        if new_out_lines:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if not out_exists:
                payload = "".join(new_out_lines).encode("utf-8")
                _atomic_write_bytes(out_path, payload, mtime_ns=st.st_mtime_ns)
            else:
                with open(out_path, "ab") as f:
                    f.write("".join(new_out_lines).encode("utf-8"))
                    f.flush()
            out_size = out_path.stat().st_size

        sessions_state[sid] = {
            "ino": st.st_ino,
            "inherited": inherited,
            "size": st.st_size,
            "mtime_ns": st.st_mtime_ns,
            "offset": new_offset,
            "seq": seq,
            "out_size": out_size,
        }
        return True, len(new_out_lines)

    raw_lines, new_offset = _read_complete_lines(jf, inherited)
    seq = 0
    out_lines: list[str] = []
    for raw in raw_lines:
        try:
            ev = json.loads(raw.decode("utf-8", errors="replace"))
        except ValueError:
            continue
        if ev.get("kind") == "model_call":
            seq += 1
            line = _build_usage_line(sid, seq, ev, fallback_model)
            if line is not None:
                out_lines.append(line)

    if out_lines:
        payload = "".join(out_lines).encode("utf-8")
        _atomic_write_bytes(out_path, payload, mtime_ns=st.st_mtime_ns)
        out_size = out_path.stat().st_size
    else:
        if inherited and out_exists:
            out_path.unlink(missing_ok=True)
        out_size = 0

    sessions_state[sid] = {
        "ino": st.st_ino,
        "inherited": inherited,
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
        "offset": new_offset,
        "seq": seq,
        "out_size": out_size,
    }
    return True, len(out_lines)


@lru_cache(maxsize=1)
def _native_cache(path: Path, stamp: tuple[int, int, int], directory: Path) -> bool:
    """Recheck T3's index only when the index itself changes, never on an idle timer."""
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        if buf.find(str(directory).encode()) < 0:
            return False
        cache = json.loads(buf[:])
    roots = [v.get("dir") for v in cache["sources"].values() if isinstance(v, dict)]
    return str(directory) in roots and any(name.startswith(str(directory) + "/") for name in cache["files"])


def usage_mode() -> str:
    """Use T3's actual scan roots, excluding the synthetic Grok mirror."""
    data = Path(os.environ.get("T3CODE_HOME") or Path.home() / ".t3") / "userdata"
    try:
        settings = json.loads((data / "settings.json").read_text())
        mirror = settings["providerInstances"].get("freehand-usage-mirror")
        if not mirror or not mirror.get("enabled") or mirror.get("usageAccess") != "allowed":
            return "disabled"
        newest = max(data.glob("usage-scan-cache-v*.json"), key=lambda p: p.stat().st_mtime_ns, default=None)
        if newest is not None:
            st = newest.stat()
            if _native_cache(newest, (st.st_ino, st.st_mtime_ns, st.st_size), SESSIONS_DIR):
                return "native"
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return "unknown"
    return "local"


def sync(target_session: str | None = None) -> tuple[int, int]:
    if target_session and (target_session in (".", "..") or Path(target_session).name != target_session):
        raise ValueError("Expected a session name")
    if usage_mode() != "local":
        return 0, 0
    FREEHAND_DIR.mkdir(parents=True, exist_ok=True)
    MIRROR_SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOCK_PATH, "a+") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        state = _load_state()
        sessions_state: dict[str, Any] = state["sessions"]

        updated_sessions = 0
        written_records = 0

        if target_session:
            sdir = SESSIONS_DIR / target_session
            if sdir.is_dir():
                changed, count = _sync_session(sdir, sessions_state)
                if changed:
                    updated_sessions += 1
                    written_records += count
        elif SESSIONS_DIR.is_dir():
            for sdir in sorted(SESSIONS_DIR.iterdir()):
                if not sdir.is_dir() or sdir.name.startswith("."):
                    continue
                changed, count = _sync_session(sdir, sessions_state)
                if changed:
                    updated_sessions += 1
                    written_records += count

            stale = [
                sid
                for sid in list(sessions_state.keys())
                if not (SESSIONS_DIR / sid / "log" / "journal.jsonl").is_file()
                and not (MIRROR_SESSIONS_DIR / sid / "updates.jsonl").is_file()
            ]
            for sid in stale:
                del sessions_state[sid]
            if stale:
                updated_sessions += 1

        if updated_sessions > 0 or not STATE_PATH.exists():
            _save_state(state)

        return updated_sessions, written_records


def main(argv: list[str]) -> int:
    target = argv[1] if len(argv) > 1 and not argv[1].startswith("-") else None
    updated, written = sync(target)
    if "--verbose" in argv or "-v" in argv:
        print(f"synced sessions={updated}, records={written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
