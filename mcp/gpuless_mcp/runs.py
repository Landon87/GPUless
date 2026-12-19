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
import sys
import time
import uuid
from pathlib import Path

from .paths import repo_root, runs_dir, trainer_path

MARK = "__GPULESS_EXIT__:"


def _train_env() -> dict:
    """Environment for a training child process.

    Training never needs the proxy — but a proxy that blocks huggingface.co turns
    model download into a 407 and wastes minutes retrying. Strip proxy vars so the
    child talks to HF directly. (The teacher call happens in the parent, which keeps
    its proxy: the Groq key is an `oc-` handle the proxy resolves.)
    """
    e = {k: v for k, v in os.environ.items() if "proxy" not in k.lower()}
    e["NO_PROXY"] = "*"
    e["no_proxy"] = "*"
    return e


def new_id(task: str) -> str:
    keep = "".join(c if (c.isalnum() or c in "-_") else "-" for c in task.lower())
    slug = keep.strip("-")[:40] or "run"
    return f"{slug}-{time.strftime('%m%d-%H%M')}-{uuid.uuid4().hex[:4]}"


def _mem_available_mb() -> int:
    """Available RAM in MB (GPULESS_FORCE_RAM_MB makes this testable)."""
    forced = os.environ.get("GPULESS_FORCE_RAM_MB")
    if forced:
        try:
            return int(forced)
        except ValueError:
            pass
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) // 1024
    except Exception:
        pass
    return 99999


def auto_fit() -> dict:
    """Pick safe (batch, max_len) for CPU LoRA training from available RAM.

    Conservative on purpose — tuned from measured runs (~0.5B fp32 base):
    batch1/len128 needed ~4.5GB available; batch2/len256 peaked ~5.2GB.
    """
    avail = _mem_available_mb()
    if avail < 2500:
        batch, max_len = 1, 96
    elif avail < 4000:
        batch, max_len = 1, 128
    elif avail < 6000:
        batch, max_len = 2, 160
    elif avail < 9000:
        batch, max_len = 3, 192
    elif avail < 14000:
        batch, max_len = 4, 256
    elif avail < 22000:
        batch, max_len = 6, 320
    else:
        batch, max_len = 8, 384
    return {"ram_mb": avail, "batch": batch, "max_len": max_len, "tight": avail < 2500}


def build_train_cmd(task: str, cmd: str = "", data: str = "", eval_data: str = "",
                    base: str = "Qwen/Qwen2.5-0.5B-Instruct", epochs: int = 3,
                    batch=None, max_len=None, out_dir=None, grad_ckpt=False):
    """Build (run_id, command, fit) for a training run.

    Uses the repo's factory unless `cmd` (custom command) is given. With the factory,
    batch/max_len default to an auto-fit for this machine's free RAM.
    `max_len=0` means auto-fit to the data (the trainer measures it after tokenizing).
    Raises RuntimeError with an actionable message when neither is available.
    """
    if cmd:
        return new_id(task), cmd, None
    # ships inside the package, so this works without a git checkout
    fac = trainer_path()
    if not fac.exists():
        raise RuntimeError(f"training factory missing (looked for {fac}) — reinstall gpuless-mcp")
    fit = auto_fit()
    auto_len = max_len is not None and int(max_len) == 0
    b = int(batch) if batch else fit["batch"]
    ml = 0 if auto_len else (int(max_len) if max_len else fit["max_len"])
    fit = {**fit, "batch": b, "max_len": ml, "auto": auto_len or not (batch or max_len)}
    r = repo_root()
    if data:
        d = data
    elif r and (r / "data" / "sft_toolcall.jsonl").exists():
        d = str(r / "data" / "sft_toolcall.jsonl")
    else:
        raise RuntimeError(
            "no training data — pass data=<path to a .jsonl>. The demo dataset only ships "
            "in the source repo; `gpuless forge --tools yourtools.json` builds one for you."
        )
    if eval_data:
        ev = eval_data
    elif r and (r / "data" / "eval_toolcall55.jsonl").exists():
        ev = str(r / "data" / "eval_toolcall55.jsonl")
    else:
        raise RuntimeError("no eval data — pass eval_data=<path to a .jsonl>")
    rid = new_id(task)
    out = Path(out_dir) if out_dir else runs_dir() / rid / "out"
    q = '"{}"'.format  # paths may contain spaces (Windows: "C:\Users\...")
    c = (f"{q(sys.executable)} {q(fac)} --data {q(d)} --eval {q(ev)} --base {q(base)} "
         f"--epochs {int(epochs)} --batch {b} --max_len {ml} --out {q(out)}")
    if grad_ckpt:
        c += " --grad_ckpt"
    return rid, c, fit


def launch_task(task: str, **kw) -> dict:
    """build_train_cmd + launch — the one path both the CLI and MCP use."""
    rid, c, fit = build_train_cmd(task, **kw)
    meta = launch(task, c, rid=rid)
    if fit:
        meta["fit"] = fit
    return meta


def launch(task: str, cmd: str, rid: str | None = None, cwd: str | None = None) -> dict:
    """Start a training command in the background. Returns run metadata."""
    rid = rid or new_id(task)
    d = runs_dir() / rid
    d.mkdir(parents=True, exist_ok=True)
    log = d / "train.log"
    if cwd is None:
        cwd = str(repo_root() or Path.home())
    with log.open("ab") as f:
        # POSIX keeps the exact exit code; cmd.exe has no $?, so it reports 0/1.
        if os.name == "nt":
            argv = ["cmd.exe", "/c", f"{cmd} && echo {MARK}0 || echo {MARK}1"]
        else:
            argv = ["/bin/sh", "-c", f"{cmd}; RC=$?; echo {MARK}$RC"]
        p = subprocess.Popen(
            argv,
            stdout=f,
            stderr=subprocess.STDOUT,
            cwd=cwd,
            start_new_session=True,
            env=_train_env(),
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
