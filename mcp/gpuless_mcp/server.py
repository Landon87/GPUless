"""gpuless-mcp — MCP server exposing the GPUless toolkit.

Tools:
    gpuless_route   route a message to tool calls with the local 64M Bouncer model
    gpuless_train   start a narrow-task training run on this machine
    gpuless_status  machine + models + training runs
    gpuless_models  list local models / run outputs
    gpuless_guide   what this is and how to use it

Transport: stdio (local). Run: `gpuless-mcp` or `python -m gpuless_mcp.server`.
"""

from __future__ import annotations

import json
import platform
import shutil
from pathlib import Path

try:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP
except ImportError:  # mcp 2.x renamed FastMCP -> MCPServer
    from mcp.server.mcpserver import MCPServer as FastMCP  # type: ignore

from . import __version__, runs as runslib
from .paths import models_dir, repo_root, runs_dir

mcp = FastMCP(
    "gpuless",
    instructions=(
        "GPUless: run and train small AI models on ordinary CPUs. "
        "Use gpuless_route to turn short messages into tool calls with the local 64M "
        "Bouncer model, gpuless_train to start narrow-task training runs on this machine, "
        "and gpuless_status / gpuless_models / gpuless_guide for state and guidance. "
        "No GPU required."
    ),
)

GUIDE = """\
# GPUless — small models. Own hardware. No bills.

GPUless is a model factory for ordinary computers. You already own a CPU; this
runs useful AI on it — no GPU, no cloud account, no per-call fees.

## What you can do here
- **gpuless_route(message)** — the local 64M "Bouncer" model maps a short
  message to executable tool calls, e.g. "run the fire scanner 15 min" ->
  {"calls":[{"t":"scan_fire","a":{"minutes":15}}]}. ~0.7s per message on a
  normal desktop CPU, once warm. First use downloads the model (~137MB) from
  Hugging Face (LandonDepaul/bouncer-64m) into ~/.gpuless/models/bouncer-64m.
- **gpuless_train(task, ...)** — start a narrow-task training run on this
  machine (LoRA factory trainer; CPU works, GPU accelerates). Runs live in
  ~/.gpuless/runs/<id>/ with a train.log; poll with gpuless_status.
- **gpuless_status / gpuless_models** — what this machine has, which models
  are local, what runs are alive/finished.

## The idea
Most real-world AI needs aren't frontier problems — they're routing, tagging,
extraction, classification. A small model trained for one narrow task can do
that at ~zero marginal cost on hardware you already own, with nothing leaving
your machine. When you truly need more, burst to a free GPU only for training.

## Links
- Repo:      https://github.com/Landon87/GPUless
- Model:     https://huggingface.co/LandonDepaul/bouncer-64m  (Apache-2.0)
- route needs torch+transformers:  pip install "gpuless-mcp[route]"

Licensing note: base MiniMind is Apache-2.0; some upstream training-data
components are CC-BY-NC — review upstream licensing before commercial use.
"""


def _human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f}{unit}" if unit != "B" else f"{n}B"
        n /= 1024.0
    return f"{n}B"


def _machine() -> dict:
    info = {
        "platform": platform.platform(),
        "cpu_count": __import__("os").cpu_count(),
        "gpu": shutil.which("nvidia-smi") is not None,
    }
    try:
        mem = {}
        for ln in Path("/proc/meminfo").read_text().splitlines():
            k, _, v = ln.partition(":")
            mem[k] = int(v.strip().split()[0]) * 1024
        info["ram_total"] = _human(mem.get("MemTotal", 0))
        info["ram_available"] = _human(mem.get("MemAvailable", 0))
    except Exception:
        pass
    try:
        info["disk_free_gpuless"] = _human(shutil.disk_usage(str(models_dir())).free)
    except Exception:
        pass
    return info


def _models() -> list:
    out = []
    md = models_dir()
    for d in sorted([p for p in md.iterdir() if p.is_dir()]):
        if d.name == "huggingface" or d.name.startswith("."):
            continue
        weights = list(d.glob("*.pth"))
        out.append(
            {
                "name": d.name,
                "path": str(d),
                "weights": [w.name for w in weights],
                "size": _human(sum(w.stat().st_size for w in weights)),
            }
        )
    return out


@mcp.tool()
def gpuless_route(message: str) -> dict:
    """Route a short user message to executable tool calls using the local 64M Bouncer model (CPU).

    Example: "run the fire scanner 15 min" -> {"calls":[{"t":"scan_fire","a":{"minutes":15}}]}.
    Returns {"calls": [...], "ms": int, "model": "bouncer-64m"}. First call on a fresh
    machine downloads the model (~137MB) from Hugging Face.
    """
    from . import bouncer as _b

    return _b.route(message)


@mcp.tool()
def gpuless_train(
    task: str,
    cmd: str = "",
    data: str = "",
    eval_data: str = "",
    base: str = "Qwen/Qwen2.5-0.5B-Instruct",
    epochs: int = 3,
) -> dict:
    """Start a narrow-task training run on this machine (background; CPU is fine, GPU if present).

    By default runs the GPUless factory trainer (factory/train_toolcall.py from a GPUless
    repo checkout) on a JSONL dataset of {"conversations":[...]} rows. Pass `cmd` to run any
    custom training command instead. The run lands in ~/.gpuless/runs/<id>/ with a train.log;
    poll it with gpuless_status(run_id).
    """
    r = repo_root()
    if not cmd:
        if r is None:
            return {
                "error": "no GPUless repo checkout found — pass cmd= (any training command) "
                "or set GPULESS_REPO to a repo path"
            }
        fac = r / "factory" / "train_toolcall.py"
        if not fac.exists():
            return {"error": f"factory trainer not found at {fac} — pass cmd="}
        d = data or str(r / "data" / "sft_toolcall.jsonl")
        ev = eval_data or str(r / "data" / "eval_toolcall55.jsonl")
        rid = runslib.new_id(task)
        out = runs_dir() / rid / "out"
        cmd = (
            f"python3 {fac} --data {d} --eval {ev} --base {base} "
            f"--epochs {int(epochs)} --out {out}"
        )
    else:
        rid = runslib.new_id(task)
    meta = runslib.launch(task, cmd, rid=rid)
    meta["note"] = (
        "training started in the background; poll with gpuless_status. CPU runs are slow "
        "but real — check train.log for loss lines and the final holdout accuracy."
    )
    return meta


@mcp.tool()
def gpuless_status(run_id: str = "") -> dict:
    """GPUless status: this machine (CPU/RAM/GPU), local models, and training runs.

    Pass run_id (or a prefix of it) to get one run's state plus a log tail.
    """
    if run_id:
        matches = sorted(d.name for d in runs_dir().iterdir() if d.is_dir() and d.name.startswith(run_id))
        if not matches:
            return {"error": f"no run matches '{run_id}'", "runs": runslib.list_runs(5)}
        return runslib.run_info(matches[-1])
    return {"version": __version__, "machine": _machine(), "models": _models(), "runs": runslib.list_runs(8)}


@mcp.tool()
def gpuless_models() -> dict:
    """List local GPUless models: downloaded weights and training-run outputs, with sizes."""
    return {"models_dir": str(models_dir()), "models": _models(), "runs": runslib.list_runs(10)}


@mcp.tool()
def gpuless_guide() -> str:
    """What GPUless is, what these tools do, hardware notes, and links."""
    return GUIDE


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
