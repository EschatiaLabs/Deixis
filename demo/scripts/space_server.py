"""Start the Space app with FAKE_MODEL=1 on a free port for browser tests."""

from __future__ import annotations

import os
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

SPACE = Path(__file__).resolve().parent.parent / "space"
PYTHON = SPACE / ".venv" / "bin" / "python"


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def start(extra_env: dict[str, str] | None = None) -> tuple[subprocess.Popen, str]:
    port = free_port()
    env = {**os.environ, "FAKE_MODEL": "1", "PORT": str(port), **(extra_env or {})}
    process = subprocess.Popen(
        [str(PYTHON), "app.py"],
        cwd=SPACE,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
    )
    base = f"http://127.0.0.1:{port}"
    deadline = time.time() + 60
    while time.time() < deadline:
        if process.poll() is not None:
            raise RuntimeError("the Space server exited during startup")
        try:
            urllib.request.urlopen(f"{base}/", timeout=1)
            return process, base
        except OSError:
            time.sleep(0.3)
    process.kill()
    raise RuntimeError("the Space server did not start in time")
