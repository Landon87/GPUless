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
from .paths import models_dir, runs_dir

_INSTRUCTIONS = (
        "GPUless runs small AI models on ordinary CPUs — no GPU, no cloud account.\n"
        "\n"
        "WHAT THE TOOLS ARE FOR\n"
        "- gpuless_route: map a short user message to tool calls. It returns the LOCAL "
        "model's best guess. The tool names come from a small catalog the model was trained "
        "on (12 generic tools, or a custom set), NOT from your own tool list. Treat the "
        "result as a suggestion: only act on a call if that tool actually exists for you; "
        "otherwise tell the user the router does not know that tool.\n"
        "- gpuless_train: start a background training run on this machine. CPU is fine.\n"
        "- gpuless_status / gpuless_models: machine state, downloaded models, run progress.\n"
        "- gpuless_guide: read this first if you are unsure which tool to use.\n"
        "\n"
        "WHEN NOT TO USE IT\n"
        "Do not use gpuless_route for open-ended reasoning, long text generation, or tools "
        "outside the loaded model's catalog — it is a small router, not an assistant.\n"
        "\n"
        "TO ROUTE TO *YOUR* TOOLS\n"
        "The user must build a router for their own tool list first: "
        "`pip install gpuless` then `gpuless forge --tools tools.json --name my-router`, "
        "and call route with model=\"my-router\"."
)

# `version=` exists in some mcp releases and was removed in others (1.30 dropped it).
# Construct defensively so the server imports across the whole `mcp<3` range instead of
# dying at import on whichever release the resolver happened to pick.
try:
    mcp = FastMCP("gpuless", version=__version__, instructions=_INSTRUCTIONS)
except TypeError:
    mcp = FastMCP("gpuless", instructions=_INSTRUCTIONS)

GUIDE = """\
# GPUless — small models. Own hardware. No bills.

GPUless is a model factory for ordinary computers. You already own a CPU; this
runs useful AI on it — no GPU, no cloud account, no per-call fees.

## What you can do here
- **gpuless_route(message, model)** — a local 64M router maps a short message to
  tool calls, e.g. "what's the weather in tokyo" ->
  {"calls":[{"t":"get_weather","a":{"city":"tokyo"}}]}. ~0.7s per message on a
  normal desktop CPU, once warm. First use downloads ~137MB from Hugging Face
  into ~/.gpuless/models/<model>.

  Two models ship:
    * `bouncer-generic` — 12 everyday tools: search_web, send_email, set_reminder,
      play_music, get_weather, create_event, set_timer, translate_text,
      summarize_text, get_directions, send_message, read_file.
    * `bouncer-64m` — demo model trained on the author's own suite (scanner,
      cameras, trades). Use it to see the mechanics, not to route real work:
      its tool names mean nothing on another machine.
- **gpuless_train(task, ...)** — start a narrow-task training run on this
  machine (LoRA factory trainer; CPU works, GPU accelerates). Runs live in
  ~/.gpuless/runs/<id>/ with a train.log; poll with gpuless_status.
- **gpuless_status / gpuless_models** — what this machine has, which models
  are local, what runs are alive/finished.

## If you are an agent reading this

`gpuless_route` is a *suggestion engine*, not an executor.

- The tool names in its reply come from the loaded model's catalog, **not** from
  the tools you have. If a returned name is not one of your tools, say so — do
  not substitute a similar-looking tool and do not invent arguments.
- A reply containing an `error` field means the model output was not parseable.
  Ask the user to rephrase; do not guess.
- Do not use it for open-ended reasoning or long-form writing. It is a 64M
  router for short utterances that map onto a small fixed tool set.
- If the user wants routing for *their* tools, they must build one first:
  `pip install gpuless` -> `gpuless new-tools` -> edit tools.json ->
  `gpuless forge --tools tools.json --name my-router`, then use
  `gpuless route --model my-router` from the CLI. This MCP tool serves only the
  bundled 64M profiles (bouncer-generic, bouncer-64m); it returns an explicit
  error for any other name rather than silently using the wrong model.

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
def gpuless_route(message: str, model: str = "bouncer-64m") -> dict:
    """Map a short user message to tool calls with a small local model (CPU, ~0.7s once warm).

    Example: "what's the weather in tokyo" ->
    {"calls":[{"t":"get_weather","a":{"city":"tokyo"}}]}

    IMPORTANT — read the result correctly:
    - The returned tool names come from the MODEL'S catalog, not from your available
      tools. Only act on a call if you actually have that tool; otherwise report that
      the router does not know it. Do not invent arguments or execute blind.
    - A non-empty "error" field means the model's output could not be parsed — ask the
      user to rephrase instead of guessing.

    model:
      "bouncer-generic" — 12 everyday tools (search, email, reminders, weather,
                          timers, calendar, translate, summarize, directions, chat, files)
      "bouncer-64m"     — demo model trained on the author's own tool suite; use it to see
                          the mechanics, not to route real work
      "<name>"          — a router the user built with `gpuless forge --tools their.json`

    First call on a fresh machine downloads ~137MB from Hugging Face into
    ~/.gpuless/models/<model>.
    """
    from . import bouncer as _b

    return _b.route(message, model)


@mcp.tool()
def gpuless_train(
    task: str,
    cmd: str = "",
    data: str = "",
    eval_data: str = "",
    base: str = "Qwen/Qwen2.5-0.5B-Instruct",
    epochs: int = 3,
    batch: int = 0,
    max_len: int = 0,
) -> dict:
    """Start a narrow-task training run on this machine (background; CPU is fine, GPU if present).

    By default runs the GPUless factory trainer (factory/train_toolcall.py from a GPUless
    repo checkout) on a JSONL dataset of {"conversations":[...]} rows; batch/max_len are
    auto-fit to this machine's free RAM (override with batch= / max_len=). Pass `cmd` to run
    any custom training command instead. The run lands in ~/.gpuless/runs/<id>/ with a
    train.log; poll it with gpuless_status(run_id).
    """
    try:
        meta = runslib.launch_task(task, cmd=cmd, data=data, eval_data=eval_data, base=base,
                                   epochs=epochs, batch=batch or None, max_len=max_len or None)
    except RuntimeError as e:
        return {"error": str(e)}
    note = (
        "training started in the background; poll with gpuless_status. CPU runs are slow "
        "but real — check train.log for loss lines and the final holdout accuracy."
    )
    if meta.get("fit"):
        f = meta["fit"]
        note += f" Auto-fit for this machine: batch={f['batch']}, max_len={f['max_len']} (RAM {f['ram_mb']} MB free)."
    meta["note"] = note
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
