"""One bash call can contain multiple independent commands. No external model or network."""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from freehand.runtime import agent as runtime


@pytest.fixture
def agent(tmp_path):
    a = runtime.Agent(tmp_path / "session")
    a.cfg.update(workdir=str(tmp_path), bash_timeout_s=4)
    return a


def test_command_schema_and_scalar_behavior(agent):
    tool, = agent.tools
    params = tool["parameters"]
    assert [s["type"] for s in params["properties"]["command"]["anyOf"]] == ["string", "array"]
    assert "max_concurrency" not in params["required"]
    for k, command in enumerate(("echo plain", ["echo plain"])):
        text = agent.tool_bash({"command": command}, k)
        assert text.startswith("plain\n[exit 0,")
        assert agent.out_path(k).read_text() == "$ echo plain\nplain\n"


def test_validate_and_veto_the_whole_batch_before_running_anything(agent, tmp_path):
    for bad in (None, 7, [], {}, ["touch BAD", " "], ["touch BAD", "\x00"], ["touch BAD", ["nested"]]):
        assert "nothing was run" in agent.tool_bash({"command": bad}, 1)
    for limit in (True, 0, -1, 1.5, "2", None):
        assert "nothing was run" in agent.tool_bash({"command": ["touch BAD"], "max_concurrency": limit}, 1)
    agent.pre_bash_hook = lambda cmd: "veto" if cmd == "blocked" else None
    assert "veto" in agent.tool_bash({"command": ["touch BAD", "blocked"], "max_concurrency": 1}, 1)
    assert not (tmp_path / "BAD").exists() and agent.meta["bash_calls"] == 0


def test_no_four_command_ceiling(agent):
    # No task can finish until all six have started.
    cmd = 'touch ready.$$; while :; do set -- ready.*; [ "$#" = 6 ] && break; sleep .01; done'
    result = agent.tool_bash({"command": [cmd] * 6}, 1)
    assert "[6/6] [exit 0," in result and result.count("[exit 0,") == 7


def test_slot_refills_before_the_slowest_peer_finishes(agent):
    # Two slots: third must release first, not wait for it. The result still follows the request order.
    commands = ["mkfifo q; read -r x <q; echo first:$x",
                "until test -p q; do sleep .01; done; echo second",
                "echo ok >q; echo third"] + [f"echo item{i}" for i in range(4, 21)]
    text = agent.tool_bash({"command": commands, "max_concurrency": 2}, 1)
    assert text.index("[1/20] first:ok") < text.index("[2/20] second") < text.index("[3/20] third")
    assert "[20/20] item20" in text and text.count("[exit 0,") == 21
    assert agent.meta["bash_calls"] == 20
    assert list(agent.out_dir.iterdir()) == [agent.out_path(1)]
    assert len((agent.log_dir / "journal.jsonl").read_text().splitlines()) == 1


@pytest.mark.parametrize("width,expected", [(1, 1), (2, 2), (999, 3)])
def test_worker_limit_does_not_limit_queue(agent, monkeypatch, width, expected):
    monkeypatch.setattr(runtime, "MAX_SHELLS", 3)
    sizes = []

    def pool(max_workers):
        sizes.append(max_workers)
        return ThreadPoolExecutor(max_workers)

    monkeypatch.setattr(runtime, "ThreadPoolExecutor", pool)
    result = agent.tool_bash({"command": ["echo ok"] * 7, "max_concurrency": width}, 1)
    assert sizes == [expected] and result.count("] ok") == 7


def test_ordered_partial_failure_and_per_shell_timeout(agent):
    seen = []
    agent.post_bash_hook = lambda cmd, rc, duration: seen.append((cmd, rc))
    commands = ["exit 7", "sleep 30", "echo last"]
    text = agent.tool_bash({"command": commands, "max_concurrency": 1, "timeout_s": 1}, 1)
    assert "[1/3] [exit 7," in text and "[2/3] [killed after 1s timeout]" in text and "[3/3] last" in text
    assert text.splitlines()[-1].startswith("[exit 7,") and len(seen) == 3 and seen[-1][1] != 0
    record = json.loads((agent.log_dir / "journal.jsonl").read_text())
    assert record["killed"] and record["exit_code"] == 7


def test_stop_cancels_live_and_queued_commands_then_allows_resume(agent, tmp_path):
    pids = [tmp_path / f"pid{i}" for i in range(2)]
    commands = [f"echo $$ > {p.name}; exec sleep 30" for p in pids] + ["touch BAD"] * 8
    with ThreadPoolExecutor(1) as pool:
        result = pool.submit(agent.tool_bash, {"command": commands, "max_concurrency": 2}, 1)
        try:
            deadline = time.monotonic() + 3
            while not all(p.exists() and p.stat().st_size for p in pids):
                assert time.monotonic() < deadline
                time.sleep(.01)
        finally:
            agent.cancel()
        with pytest.raises(runtime.Cancelled):
            result.result(timeout=2)
    for p in pids:
        with pytest.raises(ProcessLookupError):
            os.kill(int(p.read_text()), 0)
    assert not (tmp_path / "BAD").exists() and not agent._procs
    agent.reset_cancel()
    assert "again" in agent.tool_bash({"command": "echo again"}, 2)


def test_output_budget_and_file_links(agent):
    agent.cfg["tool_output_max_chars"] = 200
    text = agent.tool_bash({"command": ["printf '%04096d' 0", "echo visible"]}, 1)
    assert "visible" in text and "truncated" in text and len(text) < 600
    assert str(agent.out_path("1.1")) in text and not agent.out_path("1.2").exists()
    assert len(agent.out_path("1.1").read_text().splitlines()[-1]) == 4096
