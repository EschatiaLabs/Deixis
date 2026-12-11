"""Detached Colab driver for training stages, same style as the harness driver.

Modes via COLAB_TRAIN_MODE (start is the default):
  start   spawn the worker detached with nohup, then return
  poll    print the last progress line and RUN_RC
  worker  install requirements and run the stage module (launched via nohup)

The stage comes from COLAB_TRAIN_TASK (default sft):
  sft     train.sft  with TRAIN_SFT_ARGS   and train/requirements.txt
  grpo    train.grpo with TRAIN_GRPO_ARGS  and train/requirements-grpo.txt

Expects train/ and harness/ uploaded under /content and HF auth present
(HF_TOKEN in the environment). Configuration comes from the stage's args
variable, a single shell-like string of module arguments.
"""

import os
import shlex
import subprocess
import sys
from pathlib import Path

LOG = Path("/content/run.log")
RC = Path("/content/run.rc")
PROGRESS_PREFIXES = ("THROUGHPUT", "HUB_PUSH", "TRAIN_DONE", "RESUME", "DATA ")
TASKS = {
    "sft": ("train.sft", "TRAIN_SFT_ARGS", "requirements.txt"),
    "grpo": ("train.grpo", "TRAIN_GRPO_ARGS", "requirements-grpo.txt"),
}
TASK = os.environ.get("COLAB_TRAIN_TASK", "sft")


def poll() -> None:
    progress = None
    if LOG.is_file():
        with LOG.open(encoding="utf-8", errors="replace") as log:
            for line in log:
                stripped = line.rstrip()
                if stripped.startswith(PROGRESS_PREFIXES) or "'loss'" in stripped:
                    progress = stripped
    print(progress or "NO_PROGRESS", flush=True)
    print(f"RUN_RC={RC.read_text().strip() if RC.is_file() else 'PENDING'}", flush=True)


def worker() -> None:
    module, args_env, requirements = TASKS[TASK]
    rc = 1
    try:
        install = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "-r", f"/content/train/{requirements}"],
            check=False,
        )
        if install.returncode == 0:
            command = [sys.executable, "-u", "-m", module, *shlex.split(os.environ.get(args_env, ""))]
            rc = subprocess.run(command, cwd="/content", check=False).returncode
        else:
            rc = install.returncode
    except Exception as exc:  # noqa: BLE001 - the worker must always write the run rc file
        print(f"Training worker failed: {exc}", flush=True)
        rc = 1
    tmp = Path("/content/run.rc.tmp")
    tmp.write_text(f"{rc}\n", encoding="utf-8")
    tmp.replace(RC)


def start() -> None:
    RC.unlink(missing_ok=True)
    with LOG.open("w", encoding="utf-8") as log:
        subprocess.Popen(
            ["nohup", sys.executable, "/content/train/colab_driver.py", "--worker"],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
    print("Started detached training", flush=True)


if os.environ.get("COLAB_TRAIN_MODE") == "poll":
    poll()
elif sys.argv[1:] == ["--worker"]:
    worker()
else:
    start()
