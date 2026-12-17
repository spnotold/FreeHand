"""Exercise T3's real ACP server with isolated profiles, synthetic replies and no live transport."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("mode", ["fast", "silent", "context", "steering"])
def test_t3(mode, tmp_path):
    path = Path(__file__).resolve().parent
    subprocess.run(
        [sys.executable, "-B", str(path / "t3" / f"{mode}.py")],
        check=True,
        timeout=45,
        cwd=tmp_path,
        env={
            "PATH": os.environ["PATH"],
            "HOME": str(tmp_path),
            "PYTHONPATH": str(path.parent / "src"),
            "OFFLINE_KEY": "fake",
            "FREEHAND_HOME": str(tmp_path / ".freehand"),
            "T3CODE_HOME": str(tmp_path / ".t3"),
            "T3CODE_THREAD_ID": "offline-test",
        },
    )
