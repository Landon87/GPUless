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

HF_REPO = "LandonDepaul/bouncer-64m"
WEIGHT_NAME = "router_toolcall_v2_768.pth"
NEEDED = [
    WEIGHT_NAME,
    "model_minimind.py",
    "tokenizer.json",
    "tokenizer_config.json",
    "config_toolcall.json",
]

_MODEL = None
_TOK = None
_CFG = None


def bouncer_dir() -> Path:
    d = Path(os.environ.get("GPULESS_BOUNCER_DIR", str(models_dir() / "bouncer-64m")))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _local_release() -> Path | None:
    """A GPUless repo checkout ships the same release files under bouncer/hf-release."""
    r = repo_root()
    if r and (r / "bouncer" / "hf-release" / WEIGHT_NAME).exists():
        return r / "bouncer" / "hf-release"
    return None


def _hf_download(files, dest) -> None:
    """Download release files from HF; retry with the proxy env stripped on proxy errors."""
    from huggingface_hub import hf_hub_download

    try:
        for f in files:
            hf_hub_download(repo_id=HF_REPO, filename=f, local_dir=str(dest))
        return
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        if "proxy" not in msg.lower() and "407" not in msg:
            raise
        print(f"hf download blocked by proxy ({msg[:100]}); retrying without proxy env…")
    saved = {k: os.environ.pop(k) for k in [k for k in os.environ if "proxy" in k.lower()]}
    try:
        for f in files:
            hf_hub_download(repo_id=HF_REPO, filename=f, local_dir=str(dest))
    finally:
        os.environ.update(saved)


def ensure_model() -> Path:
    """Make sure weights/code/tokenizer/config exist locally; copy or download missing ones."""
    d = bouncer_dir()
    missing = [f for f in NEEDED if not (d / f).exists()]
    if not missing:
        return d
    local = _local_release()
    if local is not None:
        import shutil

        for f in missing:
            src = local / f
            if src.exists():
                shutil.copy2(src, d / f)
        missing = [f for f in NEEDED if not (d / f).exists()]
    if missing:
        _hf_download(missing, d)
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


def load():
    """Load (once) and return (model, tokenizer, config). Raises ImportError without torch."""
    global _MODEL, _TOK, _CFG
    if _MODEL is not None:
        return _MODEL, _TOK, _CFG
    import sys

    import torch
    from transformers import AutoTokenizer

    d = ensure_model()
    sys.path.insert(0, str(d))
    from model_minimind import MiniMindConfig, MiniMindForCausalLM  # type: ignore

    cfg = json.loads((d / "config_toolcall.json").read_text())
    tok = AutoTokenizer.from_pretrained(str(d))
    model = MiniMindForCausalLM(MiniMindConfig(hidden_size=768, num_hidden_layers=8))
    model.load_state_dict(torch.load(d / WEIGHT_NAME, map_location="cpu"), strict=True)
    model.eval()
    _MODEL, _TOK, _CFG = model, tok, cfg
    return _MODEL, _TOK, _CFG


def route(message: str) -> dict:
    """Route a message to tool calls with the local Bouncer model."""
    t0 = time.time()
    try:
        model, tok, cfg = load()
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
        "model": "bouncer-64m",
    }
    if calls is None:
        res["error"] = "model output was not valid JSON"
        res["raw"] = raw[:200]
    return res
