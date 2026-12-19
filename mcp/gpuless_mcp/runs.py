"""Training run management.

Every training job gets ~/.gpuless/runs/<id>/ containing:
    run.json    metadata (task, command, pid, status, created)
    train.log   combined stdout/stderr + a final "__GPULESS_EXIT__:<code>" marker
    out/        trainer outputs (created by the trainer itself)
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import uuid
from pathlib import Path

from .paths import repo_root, runs_dir

MARK = "__GPULESS_EXIT__:"


def new_id(task: str) -> str:
    keep = "".join(c if (c.isalnum() or c in "-_") else "-" for c in task.lower())
    slug = keep.strip("-")[:40] or "run"
    return f"{slug}-{time.strftime('%m%d-%H%M')}-{uuid.uuid4().hex[:4]}"


def build_train_cmd(task: str, cmd: str = "", data: str = "", eval_data: str = "",
                    base: str = "Qwen/Qwen2.5-0.5B-Instruct", epochs: int = 3):
    """Build (run_id, command) for a training run.

    Uses the repo's factory unless `cmd` (custom command) is given.
    Raises RuntimeError with an actionable message when neither is available.
    """
    if cmd:
        return new_id(task), cmd
    r = repo_root()
    if r is None:
        raise RuntimeError(
            "no GPUless repo checkout found — pass a custom command or set GPULESS_REPO to a repo path"
        )
    fac = r / "factory" / "train_toolcall.py"
    if not fac.exists():
        raise RuntimeError(f"factory trainer not found at {fac} — pass a custom command")
    d = data or str(r / "data" / "sft_toolcall.jsonl")
    ev = eval_data or str(r / "data" / "eval_toolcall55.jsonl")
    rid = new_id(task)
    out = runs_dir() / rid / "out"
    c = f"python3 {fac} --data {d} --eval {ev} --base {base} --epochs {int(epochs)} --out {out}"
    return rid, c


def launch_task(task: str, **kw) -> dict:
    """build_train_cmd + launch — the one path both the CLI and MCP use."""
    rid, c = build_train_cmd(task, **kw)
    return launch(task, c, rid=rid)


def launch(task: str, cmd: str, rid: str | None = None, cwd: str | None = None) -> dict:
    """Start a training command in the background. Returns run metadata."""
    rid = rid or new_id(task)
    d = runs_dir() / rid
    d.mkdir(parents=True, exist_ok=True)
    log = d / "train.log"
    wrapped = f"{cmd}; RC=$?; echo {MARK}$RC"
    if cwd is None:
        cwd = str(repo_root() or Path.home())
    with log.open("ab") as f:
        p = subprocess.Popen(
            ["/bin/bash", "-lc", wrapped],
            stdout=f,
            stderr=subprocess.STDOUT,
            cwd=cwd,
            start_new_session=True,
        )
    meta = {
        "id": rid,
        "task": task,
        "cmd": cmd,
        "pid": p.pid,
        "status": "running",
        "created": time.time(),
        "dir": str(d),
    }
    (d / "run.json").write_text(json.dumps(meta, indent=1))
    return meta


def run_info(rid: str) -> dict:
    d = runs_dir() / rid
    if not d.is_dir():
        raise FileNotFoundError(f"no such run: {rid}")
    try:
        meta = json.loads((d / "run.json").read_text())
    except Exception:
        meta = {"id": rid}
    tail, txt = "", ""
    log = d / "train.log"
    if log.exists():
        txt = log.read_text(errors="ignore")
        tail = "\n".join(txt.splitlines()[-16:])
    exited, code = False, None
    for ln in txt.splitlines():
        if MARK in ln:
            exited, code = True, ln.split(MARK)[-1].strip()
    alive = False
    pid = meta.get("pid")
    if pid and not exited:
        try:
            os.kill(int(pid), 0)
            alive = True
        except OSError:
            alive = False
    status = "running" if (alive and not exited) else ("finished" if exited else "stopped")
    if exited and code not in ("0", None):
        status = "failed"
    meta.update({"status": status, "exit_code": code, "alive": alive, "log_tail": tail[-1500:]})
    return meta


def list_runs(limit: int = 10) -> list:
    try:
        ds = [d for d in runs_dir().iterdir() if d.is_dir()]
    except FileNotFoundError:
        return []
    ds.sort(key=lambda d: d.stat().st_mtime, reverse=True)
    out = []
    for d in ds[:limit]:
        try:
            info = run_info(d.name)
        except Exception:
            info = {"id": d.name}
        out.append(
            {
                "id": info.get("id", d.name),
                "task": info.get("task"),
                "status": info.get("status"),
                "exit_code": info.get("exit_code"),
                "created": info.get("created"),
            }
        )
    return out
