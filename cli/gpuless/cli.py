#!/usr/bin/env python3
"""gpuless — train, route, and serve small task models on ordinary CPUs.

Commands:
    gpuless setup              guided first-run (writes ~/.gpuless/config.json)
    gpuless doctor             check this machine (CPU / RAM / torch / model files)
    gpuless route "message"    map a message to tool calls with the local 64M model
    gpuless models             list local models
    gpuless pull [name]        download model files from Hugging Face
    gpuless train --data ex.jsonl [--task name] [--epochs 3] [--smoke]
    gpuless runs [run_id]      list training runs / inspect one
    gpuless serve [--port N]   local endpoint: /health, /route, /v1/chat/completions

Everything runs locally. No cloud accounts required.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HOME_DIR = Path(os.environ.get("GPULESS_HOME", str(Path.home() / ".gpuless")))
CONFIG_PATH = HOME_DIR / "config.json"


def _mcp():
    try:
        from gpuless_mcp import bouncer, paths, runs
        return bouncer, paths, runs
    except ImportError:
        print("gpuless: needs the gpuless-mcp package — pip install gpuless-mcp", file=sys.stderr)
        sys.exit(2)


def _need(kind: str = "route") -> None:
    """Fail with an install command instead of an ImportError traceback.

    torch is deliberately optional (it is ~2 GB); a stranger's first command should
    tell them exactly what to install rather than dumping a stack trace.
    """
    mods = ("torch", "transformers") if kind == "route" else ("torch", "transformers", "peft")
    missing = []
    for m in mods:
        try:
            __import__(m)
        except ImportError:
            missing.append(m)
    if missing:
        extra = "route" if kind == "route" else "train"
        print(f"gpuless: {kind} needs {' + '.join(missing)}, which is not installed.", file=sys.stderr)
        print(f'  install it:  pip install "gpuless[{extra}]"', file=sys.stderr)
        sys.exit(2)


def _hum(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f}{unit}"
        n /= 1024.0
    return f"{n:.1f}TB"


def _print_agent_config() -> None:
    print("Add to your agent (Claude Desktop / Cursor / any MCP client):")
    print('  {"mcpServers": {"gpuless": {"command": "uvx", "args": ["gpuless-mcp"]}}}')
    print("OpenClaw:  openclaw mcp add gpuless --command uvx --arg gpuless-mcp")


# --------------------------------------------------------------------------- doctor
def cmd_doctor(args) -> int:
    import platform
    import shutil

    bouncer, paths, _ = _mcp()
    ok = True
    print("gpuless doctor")
    print(f"  python      : {sys.version.split()[0]} ({platform.machine()})")
    print(f"  cpu cores   : {os.cpu_count()}")
    try:
        meminfo = dict(l.split(":") for l in open("/proc/meminfo") if ":" in l)
        total = int(meminfo["MemTotal"].split()[0]) // 1024
        avail = int(meminfo["MemAvailable"].split()[0]) // 1024
        print(f"  ram         : {total / 1024:.1f} GB total, {avail} MB available")
        if avail < 3500:
            print("  warning     : low available RAM — training wants ~3.5 GB free")
    except Exception:
        pass
    gpu = shutil.which("nvidia-smi") is not None
    print(f"  gpu         : {'present (optional!)' if gpu else 'none — that is the point'}")
    try:
        import torch
        print(f"  torch       : {torch.__version__}")
    except ImportError:
        print("  torch       : NOT INSTALLED — route/serve need it: pip install \"gpuless[route]\"")
        ok = False
    try:
        import transformers
        print(f"  transformers: {transformers.__version__}")
    except ImportError:
        print("  transformers: not installed (needed for route/serve)")
    d = bouncer.bouncer_dir()
    have = all((d / f).exists() for f in bouncer.NEEDED)
    print(f"  model files : {'present' if have else 'not downloaded yet — run: gpuless pull'}")
    tr = paths.trainer_path()
    where = "bundled with gpuless-mcp" if "site-packages" in str(tr) or not paths.repo_root() else "source checkout"
    print(f"  factory     : {'present' if tr.exists() else 'MISSING'} ({where})")
    try:
        import peft  # noqa: F401
        print("  peft        : installed (training ready)")
    except ImportError:
        print('  peft        : not installed — training needs it: pip install "gpuless[train]"')
    print("  status      :", "OK" if ok else "needs attention")
    return 0 if ok else 1


# --------------------------------------------------------------------------- route
def cmd_route(args) -> int:
    _need("route")
    bouncer, _, _ = _mcp()
    if args.model and args.model in getattr(bouncer, "PROFILES", {}):
        r = bouncer.route(args.message, args.model)
    elif args.model and args.model != "bouncer-64m":
        from . import qwen_router
        r = qwen_router.route(args.message, args.model)
    else:
        r = bouncer.route(args.message)
    if args.json:
        print(json.dumps(r, ensure_ascii=False, indent=1 if args.pretty else None))
    else:
        calls = r.get("calls") or []
        if not calls:
            print("no tool calls:", (r.get("error") or r.get("raw") or "(empty)")[:140])
        for c in calls:
            a = c.get("a") or {}
            print(f"-> {c.get('t')}  {json.dumps(a, ensure_ascii=False) if a else ''}".rstrip())
        if args.verbose:
            print(f"   ({r.get('ms')} ms, {r.get('model')})")
    return 0


# --------------------------------------------------------------------------- models
def cmd_models(args) -> int:
    bouncer, paths, runs = _mcp()
    profiles = getattr(bouncer, "PROFILES", {})
    found = False
    if profiles:
        for name, p in profiles.items():
            d = paths.models_dir() / name
            have = d.is_dir() and (d / p["weight"]).exists()
            print(f"{name:24} {'downloaded' if have else 'not downloaded':14}  {p['desc']}")
            found = True
    md = paths.models_dir()
    for d in sorted(p for p in md.iterdir() if p.is_dir() and p.name not in profiles):
        w = [f for f in d.iterdir() if f.suffix in (".pth", ".gguf", ".safetensors")]
        print(f"{d.name:24} {len(w)} file(s)  {_hum(sum(f.stat().st_size for f in w)):>8}")
        found = True
    if not found:
        print("no models yet — run: gpuless pull")
    fdir = HOME_DIR / "forge"
    if fdir.exists():
        ffound = False
        for d in sorted(p for p in fdir.iterdir() if (p / "config.json").exists()):
            try:
                cfg = json.loads((d / "config.json").read_text())
            except Exception:
                cfg = {}
            if (d / "adapter-merged").exists():
                state = "trained"
            elif cfg.get("dry_run"):
                state = "dry-run — not trained"
            else:
                state = "training/pending"
            print(f"forge/{d.name:18} {len(cfg.get('tools', []))} tools  [{state}]")
            ffound = True
        if ffound:
            print('  (route yours: gpuless route --model <name> "msg")')
    rows = [r for r in runs.list_runs(20) if r.get("status")]
    if rows:
        print("\ntraining runs:")
        for r in rows[:10]:
            print(f"  {r.get('id'):38} {r.get('status')}")
    return 0


# --------------------------------------------------------------------------- pull
def cmd_pull(args) -> int:
    bouncer, _, _ = _mcp()
    name = args.name or "bouncer-64m"
    profiles = getattr(bouncer, "PROFILES", {})
    if profiles and name not in profiles:
        print(f"unknown model {name!r}; available: {', '.join(profiles)}", file=sys.stderr)
        return 1
    print(f"fetching {name} (first time ~137 MB; local repo copies are instant)…")
    if profiles:
        print(f"  {profiles[name]['desc']}")
    d = bouncer.ensure_model(name)
    print(f"ready → {d}")
    return 0


# --------------------------------------------------------------------------- train
def cmd_train(args) -> int:
    _need("train")
    _, _, runs = _mcp()
    if args.data and not Path(args.data).exists():
        print(f"gpuless: data file not found: {args.data}", file=sys.stderr)
        return 2
    epochs = 1 if args.smoke else args.epochs
    try:
        meta = runs.launch_task(
            args.task,
            cmd=args.cmd or "",
            data=args.data or "",
            eval_data=args.eval_data or "",
            base=args.base,
            epochs=epochs,
            batch=args.batch or None,
            max_len=args.max_len or None,
        )
    except RuntimeError as e:
        print(f"gpuless: {e}", file=sys.stderr)
        return 2
    print(f"training started: {meta['id']}")
    if meta.get("fit"):
        f = meta["fit"]
        how = "auto-fit" if f.get("auto") else "manual"
        print(f"  fit  : batch={f['batch']} max_len={f['max_len']} ({how}, RAM {f['ram_mb']} MB free)")
        if f.get("tight"):
            print("  warn : RAM is tight — the run may be slow or fail; close other apps first")
    print(f"  log  : {meta['dir']}/train.log")
    print(f"  watch: gpuless runs {meta['id']}")
    if args.smoke:
        print("  (smoke: 1 epoch)")
    return 0


# --------------------------------------------------------------------------- runs
def cmd_runs(args) -> int:
    _, _, runs = _mcp()
    if args.run_id:
        name = args.run_id
        try:
            info = runs.run_info(name)
        except FileNotFoundError:
            matches = [d.name for d in runs.runs_dir().iterdir() if d.is_dir() and d.name.startswith(name)]
            if not matches:
                print(f"no run matches {name!r}", file=sys.stderr)
                return 1
            info = runs.run_info(sorted(matches)[-1])
        print(f"{info.get('id')}  [{info.get('status')}]")
        print(f"  task: {info.get('task')}")
        if info.get("exit_code") is not None:
            print(f"  exit: {info.get('exit_code')}")
        tail = info.get("log_tail") or ""
        if tail:
            print("  --- log tail ---")
            for l in tail.splitlines()[-12:]:
                print("  " + l)
        return 0
    rows = runs.list_runs(15)
    if not rows:
        print("no runs yet — try: gpuless train --data my-examples.jsonl --smoke")
        return 0
    for r in rows:
        print(f"{r.get('id'):38} {str(r.get('status')):10} {r.get('task') or ''}")
    return 0


# --------------------------------------------------------------------------- forge
STARTER_TOOLS = [
    {"name": "search_web", "description": "search the internet for information", "args": {"query": "string"}},
    {"name": "send_email", "description": "send an email to someone", "args": {"to": "string", "subject": "string", "body": "string"}},
    {"name": "set_reminder", "description": "remind me to do something later", "args": {"what": "string", "when": "string"}},
    {"name": "play_music", "description": "play music, an artist, or a playlist", "args": {"query": "string"}},
    {"name": "get_weather", "description": "current weather for a place", "args": {"city": "string"}},
    {"name": "create_event", "description": "put something on the calendar", "args": {"title": "string", "when": "string"}},
    {"name": "set_timer", "description": "start a countdown timer", "args": {"minutes": "number"}},
    {"name": "translate_text", "description": "translate text into another language", "args": {"text": "string", "language": "string"}},
    {"name": "summarize_text", "description": "summarize a long piece of text", "args": {"text": "string"}},
    {"name": "get_directions", "description": "directions to a place", "args": {"destination": "string"}},
    {"name": "send_message", "description": "send a chat message on slack or discord", "args": {"channel": "string", "text": "string"}},
    {"name": "read_file", "description": "read a file from disk", "args": {"path": "string"}},
]


def cmd_new_tools(args) -> int:
    """Write a starter tool catalog so the first forge is one command, not a research project."""
    out = Path(getattr(args, "out", "") or "tools.json")
    if out.exists() and not args.force:
        print(f"gpuless: {out} already exists — pass --force to overwrite", file=sys.stderr)
        return 2
    out.write_text(json.dumps({"tools": STARTER_TOOLS}, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {out} — {len(STARTER_TOOLS)} example tools")
    print("  edit it to match your own tools, then:")
    print(f"    gpuless forge --tools {out} --name my-router")
    return 0


def cmd_forge(args) -> int:
    from . import forge as fg

    _need("train")
    fg.run_forge(args.tools, name=args.name, samples=args.samples, key=args.key,
                 dry_run=args.dry_run, epochs=args.epochs, base=args.base)
    return 0


# --------------------------------------------------------------------------- serve
def _make_handler(model: str = ""):
    from http.server import BaseHTTPRequestHandler

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def _send(self, obj, code=200):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            mname = model or "bouncer-64m"
            if self.path == "/health":
                return self._send({"ok": True, "model": mname})
            if self.path == "/v1/models":
                return self._send({"object": "list",
                                   "data": [{"id": mname, "object": "model", "owned_by": "gpuless"}]})
            return self._send({"error": "not found",
                               "endpoints": ["/health", "/route", "/v1/chat/completions"]}, 404)

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            try:
                req = json.loads(self.rfile.read(n) or b"{}")
            except Exception:
                return self._send({"error": "invalid json"}, 400)
            if self.path == "/route":
                msg = str(req.get("message", ""))
            elif self.path == "/v1/chat/completions":
                msg = ""
                for m in reversed(req.get("messages") or []):
                    if isinstance(m, dict) and m.get("role") == "user":
                        msg = str(m.get("content") or "")
                        break
            else:
                return self._send({"error": "not found"}, 404)
            if model and model != "bouncer-64m":
                from . import qwen_router
                r = qwen_router.route(msg, model)
            else:
                from gpuless_mcp.bouncer import route as _route
                r = _route(msg)
            if self.path == "/route":
                return self._send(r)
            content = json.dumps({"calls": r.get("calls", [])})
            return self._send({
                "id": f"gpuless-{int(time.time() * 1000)}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": r.get("model", "bouncer-64m"),
                "choices": [{"index": 0,
                             "message": {"role": "assistant", "content": content},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            })

    return Handler


def cmd_serve(args) -> int:
    from http.server import ThreadingHTTPServer
    _need("route")
    mname = getattr(args, "model", "") or "bouncer-64m"
    print(f"gpuless serve — http://127.0.0.1:{args.port}  (model: {mname})")
    print("endpoints: /health, /route, /v1/chat/completions  (model loads on first request)")
    print("Ctrl+C to stop.")
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), _make_handler(mname))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    return 0


# --------------------------------------------------------------------------- setup
def cmd_setup(args) -> int:
    interactive = sys.stdin.isatty() and not args.yes
    cfg = {}
    if CONFIG_PATH.exists():
        try:
            cfg = json.loads(CONFIG_PATH.read_text())
        except Exception:
            cfg = {}
    if not interactive:
        cfg.setdefault("path", "agent")
        cfg["setup_done"] = True
        CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        CONFIG_PATH.write_text(json.dumps(cfg, indent=1))
        print("gpuless: non-interactive defaults recorded (run `gpuless setup` in a terminal for the guided version)")
        _print_agent_config()
        return 0

    print("Welcome to GPUless — small models on your own computer.\n")
    print("What do you want to do?")
    print("  1) Give my agent a local brain      (recommended — 30 seconds)")
    print("  2) Train a model on my own data     (CPU, ~20 min)")
    print("  3) Just download a model            (offline use, any runner)")
    try:
        choice = input("Pick 1/2/3 [1]: ").strip() or "1"
        path = {"1": "agent", "2": "train", "3": "model"}.get(choice, "agent")
        groq = input("Groq API key for auto-labeling (optional — Enter to skip): ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\n(aborted)")
        return 1
    if groq:
        cfg["groq_key"] = groq
    cfg["path"] = path
    cfg["setup_done"] = True
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(cfg, indent=1))
    try:
        os.chmod(CONFIG_PATH, 0o600)
    except Exception:
        pass

    if path in ("agent", "model") or args.pull:
        try:
            ans = input("Download the 64M Bouncer model now (~137 MB)? [Y/n]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            ans = "n"
        if ans in ("", "y", "yes"):
            bouncer, _, _ = _mcp()
            print("downloading…")
            bouncer.ensure_model()
            print("model ready.")
    print()
    _print_agent_config()
    print("\nDone — everything runs local & offline from here.")
    return 0


# --------------------------------------------------------------------------- main
def _print_overview() -> None:
    print("gpuless — small AI models on ordinary CPUs. No GPU, no cloud bills.\n")
    print("  gpuless setup              guided first run (start here)")
    print("  gpuless route \"message\"    map a message to tool calls")
    print("  gpuless train --data X     train on your own examples (CPU)")
    print("  gpuless forge --tools T    train a router for YOUR tools")
    print("  gpuless serve              local /v1 endpoint for your apps")
    print("  gpuless doctor             check this machine")
    print("  gpuless models | pull      model state / download")
    print("  gpuless runs [id]          training runs")
    print("\nDocs: https://github.com/Landon87/GPUless")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="gpuless",
                                description="Small AI models on ordinary CPUs — train, route, serve.")
    try:
        from . import __version__ as _v
    except Exception:
        _v = "unknown"
    p.add_argument("--version", action="version", version=f"gpuless {_v}")
    sub = p.add_subparsers(dest="cmd")

    s = sub.add_parser("setup", help="guided first-run setup")
    s.add_argument("--yes", action="store_true", help="non-interactive defaults")
    s.add_argument("--pull", action="store_true", help="always offer/perform the model download")
    s.set_defaults(_fn=cmd_setup)

    s = sub.add_parser("doctor", help="check this machine")
    s.set_defaults(_fn=cmd_doctor)

    s = sub.add_parser("route", help="route a message to tool calls")
    s.add_argument("message")
    s.add_argument("--model", default="", help="model name (default: bouncer-64m)")
    s.add_argument("--json", action="store_true")
    s.add_argument("--pretty", action="store_true")
    s.add_argument("-v", "--verbose", action="store_true")
    s.set_defaults(_fn=cmd_route)

    s = sub.add_parser("models", help="list local models")
    s.set_defaults(_fn=cmd_models)

    s = sub.add_parser("pull", help="download model files")
    s.add_argument("name", nargs="?")
    s.set_defaults(_fn=cmd_pull)

    s = sub.add_parser("train", help="start a training run (CPU)")
    s.add_argument("--data")
    s.add_argument("--eval-data")
    s.add_argument("--task", default="my-task")
    s.add_argument("--base", default="Qwen/Qwen2.5-0.5B-Instruct")
    s.add_argument("--epochs", type=int, default=3)
    s.add_argument("--batch", type=int, default=0, help="override auto-fit batch size")
    s.add_argument("--max-len", type=int, default=0, dest="max_len",
                   help="override auto-fit max sequence length")
    s.add_argument("--cmd", help="custom training command instead of the factory")
    s.add_argument("--smoke", action="store_true", help="1 epoch sanity run")
    s.set_defaults(_fn=cmd_train)

    s = sub.add_parser("new-tools", help="write a starter tools.json to edit")
    s.add_argument("--out", default="tools.json", help="where to write it (default: ./tools.json)")
    s.add_argument("--force", action="store_true", help="overwrite an existing file")
    s.set_defaults(_fn=cmd_new_tools)

    s = sub.add_parser("forge", help="train a router for YOUR tools (data -> train -> eval)")
    s.add_argument("--tools", required=True, help="JSON file with your tool list")
    s.add_argument("--name", help="model name (default: tools file name)")
    s.add_argument("--samples", type=int, default=96, help="training messages to generate")
    s.add_argument("--key", help="Groq API key (default: env GROQ_API_KEY or setup config)")
    s.add_argument("--epochs", type=int, default=2)
    s.add_argument("--base", default=None, help="base model (default: Qwen2.5-0.5B-Instruct)")
    s.add_argument("--dry-run", action="store_true", help="generate data only; show samples")
    s.set_defaults(_fn=cmd_forge)

    s = sub.add_parser("runs", help="training runs (list or inspect one)")
    s.add_argument("run_id", nargs="?")
    s.set_defaults(_fn=cmd_runs)

    s = sub.add_parser("serve", help="local HTTP endpoint")
    s.add_argument("--port", type=int, default=8020)
    s.add_argument("--model", default="", help="model name (default: bouncer-64m)")
    s.set_defaults(_fn=cmd_serve)

    args = p.parse_args(argv)
    fn = getattr(args, "_fn", None)
    if fn is None:
        _print_overview()
        return 0
    return fn(args) or 0


if __name__ == "__main__":
    sys.exit(main())
