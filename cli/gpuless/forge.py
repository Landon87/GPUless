"""gpuless forge — turn YOUR tool list into YOUR router.

Pipeline:  tools.json  ->  teacher-generated training data (Groq)  ->  CPU training
           ->  eval  ->  a model you can route with (`gpuless route --model <name>`).

No GPU. The only requirement is a free Groq key for data generation (or bring your own
labeled JSONL and skip straight to `gpuless train`).
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
TEACHER = "openai/gpt-oss-120b"
TEACHER_FALLBACKS = ["qwen/qwen3.8-27b", "openai/gpt-oss-20b"]
UA = "gpuless-forge/0.1 (+https://github.com/Landon87/GPUless)"
MAX_RETRIES, BASE_BACKOFF, MAX_BACKOFF, TIMEOUT = 5, 3.0, 60.0, 120.0

GEN_SYSTEM = (
    "You are a data generator for tool-routing datasets. Produce realistic, diverse SHORT "
    "user messages that a person might send to an AI assistant, each with the exact tool "
    "call(s) it should trigger. Messages are casual: lowercase, slang, typos, fragments. "
    "Output ONLY a JSON array, no prose."
)


def _home() -> Path:
    return Path(os.environ.get("GPULESS_HOME", str(Path.home() / ".gpuless")))


def teacher_key(explicit: str | None = None) -> str | None:
    if explicit:
        return explicit
    if os.environ.get("GROQ_API_KEY"):
        return os.environ["GROQ_API_KEY"]
    cfg = _home() / "config.json"
    if cfg.exists():
        try:
            k = json.loads(cfg.read_text()).get("groq_key")
            if k:
                return k
        except Exception:
            pass
    return None


def _post(payload: dict, key: str) -> dict:
    req = urllib.request.Request(
        GROQ_URL,
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": UA},
    )
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        return json.loads(r.read())


def groq_chat(key: str, model: str, system: str, user: str, temperature: float = 1.0) -> str:
    last = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            d = _post({"model": model,
                       "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                       "temperature": temperature, "max_tokens": 4000}, key)
            return d["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:
            snip = e.read()[:200].decode("utf-8", "replace")
            if e.code == 429:
                ra = float(e.headers.get("Retry-After") or 0) or min(BASE_BACKOFF * 2 ** (attempt - 1), MAX_BACKOFF)
                last = f"rate limited ({ra:.0f}s)"
                time.sleep(ra)
            elif 500 <= e.code < 600:
                last = f"HTTP {e.code}: {snip}"
                time.sleep(min(BASE_BACKOFF * 2 ** (attempt - 1), MAX_BACKOFF))
            else:
                raise RuntimeError(f"teacher HTTP {e.code}: {snip}")
        except Exception as e:
            last = f"network: {e}"
            time.sleep(min(BASE_BACKOFF * 2 ** (attempt - 1), MAX_BACKOFF))
    raise RuntimeError(f"teacher failed after {MAX_RETRIES} tries: {last}")


def load_tools(path: str) -> list:
    """Load a tool list. Accepts [{name, description, args}] / {"tools":[...]} / MCP-style
    entries ({name, description, inputSchema}) and normalizes to name/description/args."""
    data = json.loads(Path(path).read_text())
    if isinstance(data, dict):
        data = data.get("tools") or data.get("functions") or []
    tools = []
    for t in data:
        if not isinstance(t, dict):
            continue
        name = str(t.get("name", "")).strip()
        if not name or not re.fullmatch(r"[a-zA-Z0-9_.-]{1,64}", name):
            raise SystemExit(f"forge: bad tool name: {name!r}")
        desc = " ".join(str(t.get("description", "")).split())[:110]
        args = t.get("args") or {}
        if not args and isinstance(t.get("inputSchema"), dict):
            props = t["inputSchema"].get("properties") or {}
            args = {k: (v.get("type", "str") if isinstance(v, dict) else "str") for k, v in props.items()}
        args = {str(k): str(v)[:40] for k, v in (args or {}).items()}
        tools.append({"name": name, "description": desc, "args": args})
    names = [t["name"] for t in tools]
    if len(tools) < 2:
        raise SystemExit("forge: need at least 2 tools in the file")
    if len(tools) > 64:
        raise SystemExit("forge: too many tools (max 64)")
    if len(set(names)) != len(names):
        raise SystemExit("forge: duplicate tool names in the file")
    return tools


def catalog(tools: list) -> str:
    parts = []
    for t in tools:
        a = ",".join(f"{k}:{v}" for k, v in t["args"].items())
        d = f" — {t['description']}" if t["description"] else ""
        parts.append(f"{t['name']}{{{a}}}{d}")
    return "; ".join(parts)


def label_prompt(tools: list) -> str:
    return (
        "You are a tool router. Map the user message to tool calls.\n"
        f"Tools: {catalog(tools)}; unknown{{}}\n"
        "Rules: exact JSON only; a = args object (may be empty, omit unknown args); "
        "max 3 calls in order; copy names/numbers from the message into args; unknown when unclear.\n"
        "MESSAGE: {rule}\n"
        'Reply with ONLY compact JSON: {"calls":[{"t":"<tool>","a":{}}]}'
    )


def gen_prompt(tools: list, n: int) -> str:
    lines = []
    for t in tools:
        d = f"  # {t['description']}" if t["description"] else ""
        lines.append(f"- {t['name']} {json.dumps(t['args'])}{d}")
    return (
        f"Generate {n} DIVERSE messages a user might send to an AI assistant, each with the exact "
        "tool call(s) it should trigger. About 85% single-call and 15% multi-call (2-3 calls in order). "
        "Cover every tool roughly evenly. Vary phrasing, punctuation (often none), slang and typos; "
        "1-20 words. Avoid repeating phrasings.\n"
        "Tool catalog (t / args):\n" + "\n".join(lines) + "\n"
        'Return exactly a JSON array of objects: '
        '[{"rule":"<message>","t":"<primary tool>","call":{"calls":[{"t":"<tool>","a":{}}]}}]'
    )


def _extract_array(txt: str):
    i, j = txt.find("["), txt.rfind("]")
    if i == -1 or j <= i:
        return None
    try:
        return json.loads(txt[i:j + 1])
    except Exception:
        return None


def generate(tools: list, key: str, samples: int = 96, batch: int = 16, verbose: bool = True) -> list:
    rows, seen = [], set()
    valid_names = {t["name"] for t in tools} | {"unknown"}
    batches = max(3, (samples + batch - 1) // batch + 1)  # spare batch; stops early
    models = [TEACHER] + TEACHER_FALLBACKS
    empty_streak = 0
    for b in range(batches):
        want = min(batch, samples - len(rows))
        if want <= 0:
            break
        model = models[b % len(models)]
        txt = groq_chat(key, model, GEN_SYSTEM, gen_prompt(tools, want))
        arr = _extract_array(txt) or []
        got = 0
        for ex in arr:
            try:
                rule = str(ex.get("rule", "")).strip()
                calls = (ex.get("call") or {}).get("calls")
                if not rule or not isinstance(calls, list) or not calls:
                    continue
                norm = []
                for c in calls:
                    t = str(c.get("t", "")).strip()
                    if t not in valid_names:
                        raise ValueError("unknown tool")
                    a = c.get("a") or {}
                    if not isinstance(a, dict):
                        a = {}
                    norm.append({"t": t, "a": a})
                if rule.lower() in seen:
                    continue
                seen.add(rule.lower())
                rows.append({"rule": rule, "calls": norm})
                got += 1
            except Exception:
                continue
        if verbose:
            print(f"  batch {b + 1}/{batches} ({model}): +{got} (total {len(rows)})", flush=True)
        empty_streak = empty_streak + 1 if got == 0 else 0
        if empty_streak >= 2:
            break
    return rows


def build_rows(rows: list, lp: str, holdout: float = 0.12):
    """Split into (sft_rows, eval_rows) in the factory's conversations format."""
    import random

    rows = list(rows)
    random.Random(7).shuffle(rows)
    if len(rows) >= 20:
        n_eval = max(4, int(len(rows) * holdout))
    else:
        n_eval = max(2, len(rows) // 6)
    ev, sft = rows[:n_eval], rows[n_eval:]

    def mk(r):
        return {"conversations": [
            {"role": "user", "content": lp.replace("{rule}", r["rule"])},
            {"role": "assistant", "content": json.dumps({"calls": r["calls"]}, ensure_ascii=False)},
        ]}

    return [mk(r) for r in sft], [mk(r) for r in ev]


def _suggest_max_len(sft_rows: list) -> int:
    """Rough character-based estimate, for display only. The trainer measures the
    real token length (max_len=0) because a too-small budget silently truncates
    the answer and the model learns garbage."""
    try:
        mx = max(len(r["conversations"][0]["content"]) + len(r["conversations"][1]["content"]) for r in sft_rows)
    except Exception:
        return 320
    return max(256, min(640, (int(mx / 3.2) + 63) // 64 * 64))


def run_forge(tools_path: str, name: str | None = None, samples: int = 96, key: str | None = None,
              dry_run: bool = False, epochs: int = 2, base: str | None = None, verbose: bool = True) -> dict:
    tools = load_tools(tools_path)
    lp = label_prompt(tools)
    slug = re.sub(r"[^a-z0-9-]+", "-", (name or Path(tools_path).stem).lower()).strip("-") or "my-router"
    fdir = _home() / "forge" / slug
    fdir.mkdir(parents=True, exist_ok=True)

    k = teacher_key(key)
    if not k:
        raise SystemExit("forge: need a teacher key — set GROQ_API_KEY, pass --key, or run `gpuless setup`")
    if samples < 12:
        raise SystemExit(f"forge: --samples {samples} is too small — use at least 12 (96 is the default and gives a real holdout)")
    print(f"forge: {len(tools)} tools · ~{samples} training messages · teacher = Groq")
    rows = generate(tools, k, samples=samples, verbose=verbose)
    if len(rows) < 12:
        raise SystemExit(f"forge: teacher produced too few valid examples ({len(rows)}) — retry or raise --samples")
    sft, ev = build_rows(rows, lp)
    (fdir / "data").mkdir(exist_ok=True)
    (fdir / "data" / "sft.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sft) + "\n")
    (fdir / "data" / "eval.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ev) + "\n")
    cfg = {"name": slug, "kind": "forge-router", "base": base or "Qwen/Qwen2.5-0.5B-Instruct",
           "tools": tools, "label_prompt": lp, "created": int(time.time()),
           "dry_run": bool(dry_run),
           "samples": {"train": len(sft), "eval": len(ev)}}
    (fdir / "config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False))
    print(f"forge: data ready → {fdir / 'data'} ({len(sft)} train / {len(ev)} eval)")

    if dry_run:
        print("forge: dry-run — sample of generated examples:")
        for r in rows[:4]:
            print("  •", r["rule"], "→", json.dumps({"calls": r["calls"]}, ensure_ascii=False))
        print(f"forge: run for real:  gpuless forge --tools {tools_path} --name {slug}")
        return {"slug": slug, "dir": str(fdir), "train": len(sft), "eval": len(ev), "dry_run": True}

    from gpuless_mcp import runs as _runs

    sug = _suggest_max_len(sft)
    out_dir = fdir / "adapter"
    try:
        meta = _runs.launch_task(slug, data=str(fdir / "data" / "sft.jsonl"),
                                 eval_data=str(fdir / "data" / "eval.jsonl"),
                                 base=cfg["base"], epochs=epochs, out_dir=str(out_dir),
                                 max_len=0, batch=1, grad_ckpt=True)
    except RuntimeError as e:
        raise SystemExit(f"forge: {e} (training needs a GPUless repo checkout or GPULESS_REPO)")
    fit = meta.get("fit") or {}
    print(f"forge: training started → run {meta['id']}")
    _ml = fit.get('max_len')
    print(f"  fit  : batch={fit.get('batch')} max_len={'auto' if not _ml else _ml} "
          f"(RAM {fit.get('ram_mb')} MB free, grad-ckpt on)")
    print(f"  log  : {meta['dir']}/train.log")
    print(f"  watch: gpuless runs {meta['id']}")
    print(f"  route: gpuless route --model {slug} \"your message\"   (when training finishes)")
    return {"slug": slug, "dir": str(fdir), "run_id": meta["id"], "model_dir": str(out_dir) + "-merged"}
