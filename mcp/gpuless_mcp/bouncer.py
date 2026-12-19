"""Bouncer-64m inference — the local tool router.

Runs the 64M-parameter tool-call router on CPU. Model files (134MB weights +
code + tokenizer + prompt config) are fetched from Hugging Face
(LandonDepaul/bouncer-64m) into ~/.gpuless/models/bouncer-64m on first use.

torch/transformers are imported lazily so the rest of the server (status,
guide, models) works without them installed.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from .paths import models_dir, repo_root

# Two routers ship: the original demo (trained on the author's tools) and a generic
# one built for strangers. Same 64M architecture, different weights + prompt config.
PROFILES = {
    "bouncer-64m": {
        "repo": "LandonDepaul/bouncer-64m",
        "weight": "router_toolcall_v2_768.pth",
        "config": "config_toolcall.json",
        "desc": "demo router — the author's own suite (scanner, cameras, trades, banking)",
    },
    "bouncer-generic": {
        "repo": "LandonDepaul/bouncer-generic-64m",
        "weight": "bouncer_generic_768.pth",
        "config": "config_toolcall_generic.json",
        "desc": "generic router — 12 everyday tools (search, email, reminders, weather, timers…)",
    },
}
DEFAULT_PROFILE = "bouncer-64m"

_CACHE: dict = {}


def profile(name: str | None = None) -> dict:
    return PROFILES.get(name or DEFAULT_PROFILE) or PROFILES[DEFAULT_PROFILE]


def needed(name: str | None = None) -> list:
    p = profile(name)
    return [p["weight"], "model_minimind.py", "tokenizer.json", "tokenizer_config.json", p["config"]]


NEEDED = needed()  # kept for callers that read the module constant


def bouncer_dir(name: str | None = None) -> Path:
    slug = name if name in PROFILES else DEFAULT_PROFILE
    d = Path(os.environ.get("GPULESS_BOUNCER_DIR", str(models_dir() / slug)))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _local_release(name: str | None = None) -> Path | None:
    """A GPUless repo checkout ships the default release under bouncer/hf-release."""
    r = repo_root()
    p = profile(name)
    if r and (r / "bouncer" / "hf-release" / p["weight"]).exists():
        return r / "bouncer" / "hf-release"
    return None


def _hf_download(files, dest, repo: str | None = None) -> None:
    """Download release files from HF; retry with the proxy env stripped on proxy errors."""
    from huggingface_hub import hf_hub_download
    repo = repo or profile()["repo"]

    try:
        for f in files:
            hf_hub_download(repo_id=repo, filename=f, local_dir=str(dest))
        return
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        if "proxy" not in msg.lower() and "407" not in msg:
            raise
        print(f"hf download blocked by proxy ({msg[:100]}); retrying without proxy env…")
    saved = {k: os.environ.pop(k) for k in [k for k in os.environ if "proxy" in k.lower()]}
    try:
        for f in files:
            hf_hub_download(repo_id=repo, filename=f, local_dir=str(dest))
    finally:
        os.environ.update(saved)


def ensure_model(name: str | None = None) -> Path:
    """Make sure weights/code/tokenizer/config exist locally; copy or download missing ones."""
    p = profile(name)
    files = needed(name)
    d = bouncer_dir(name)
    missing = [f for f in files if not (d / f).exists()]
    if not missing:
        return d
    local = _local_release(name)
    if local is not None:
        import shutil

        for f in missing:
            src = local / f
            if src.exists():
                shutil.copy2(src, d / f)
        missing = [f for f in files if not (d / f).exists()]
    if missing:
        _hf_download(missing, d, p["repo"])
    return d


def parse_calls(txt: str):
    """Extract {"calls": [...]} out of raw model output; None if not parseable."""
    i, j = txt.find("{"), txt.rfind("}")
    if i == -1 or j <= i:
        return None
    try:
        obj = json.loads(txt[i:j + 1])
    except Exception:
        return None
    calls = obj.get("calls")
    if not isinstance(calls, list) or not calls:
        return None
    if not all(isinstance(c, dict) and isinstance(c.get("t"), str) for c in calls):
        return None
    return calls


def load(name: str | None = None):
    """Load (once) and return (model, tokenizer, config). Raises ImportError without torch."""
    slug = name if name in PROFILES else DEFAULT_PROFILE
    if slug in _CACHE:
        return _CACHE[slug]
    import sys

    import torch
    from transformers import AutoTokenizer

    p = profile(slug)
    d = ensure_model(slug)
    sys.path.insert(0, str(d))
    from model_minimind import MiniMindConfig, MiniMindForCausalLM  # type: ignore

    cfg = json.loads((d / p["config"]).read_text())
    tok = AutoTokenizer.from_pretrained(str(d))
    model = MiniMindForCausalLM(MiniMindConfig(hidden_size=768, num_hidden_layers=8))
    model.load_state_dict(torch.load(d / p["weight"], map_location="cpu"), strict=True)
    model.eval()
    _CACHE[slug] = (model, tok, cfg)
    return _CACHE[slug]


def route(message: str, model_name: str | None = None) -> dict:
    """Route a message to tool calls with the local Bouncer model."""
    t0 = time.time()
    if model_name and model_name not in PROFILES:
        # Silent fallback would route the user's text through a model that knows a
        # different tool set — wrong answers delivered confidently. Fail loudly.
        return {
            "calls": [],
            "error": f"unknown router {model_name!r}",
            "available": sorted(PROFILES),
            "hint": "build your own with `gpuless forge --tools tools.json --name <name>` "
                    "and use `gpuless route --model <name>` from the CLI",
            "ms": int((time.time() - t0) * 1000),
            "model": model_name,
        }
    slug = model_name if model_name in PROFILES else DEFAULT_PROFILE
    try:
        model, tok, cfg = load(slug)
    except ImportError as e:
        return {
            "error": "route needs torch + transformers (CPU wheels are fine): "
            "pip install \"gpuless-mcp[route]\"",
            "detail": str(e)[:160],
        }
    import torch

    prompt = cfg["label_prompt"].replace("{rule}", message)
    conv = [{"role": "user", "content": prompt}]
    try:
        text = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True, open_thinking=False)
    except TypeError:
        text = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
    inp = tok(text, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(
            inputs=inp["input_ids"],
            attention_mask=inp["attention_mask"],
            max_new_tokens=120,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
    raw = tok.decode(out[0][len(inp["input_ids"][0]):], skip_special_tokens=True).strip()
    calls = parse_calls(raw)
    res = {
        "calls": calls or [],
        "ms": int((time.time() - t0) * 1000),
        "model": slug,
    }
    if calls is None:
        res["error"] = "model output was not valid JSON"
        res["raw"] = raw[:200]
    return res
