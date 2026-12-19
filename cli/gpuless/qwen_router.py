"""Inference for forged routers (Qwen-based models made by `gpuless forge`).

A forged model directory (~/.gpuless/forge/<name>/) contains:
    config.json      — tools + label_prompt (how to prompt this router)
    adapter-merged/  — the trained model (merged, ready to load)
    data/            — the training/eval data it was built from
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

_MODEL = None
_TOK = None
_CFG = None
_DIR = None


def model_dir(name: str) -> Path:
    p = Path(name)
    if (p / "config.json").exists():
        return p
    home = Path(os.environ.get("GPULESS_HOME", str(Path.home() / ".gpuless")))
    for c in (home / "forge" / name, home / "models" / name):
        if (c / "config.json").exists():
            return c
    raise SystemExit(f"route: unknown model {name!r} — look in ~/.gpuless/forge/ (make one: gpuless forge --tools tools.json)")


def load(name: str):
    global _MODEL, _TOK, _CFG, _DIR
    d = model_dir(name)
    if _DIR == d and _MODEL is not None:
        return _MODEL, _TOK, _CFG
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    merged = None
    for c in (d / "adapter-merged", d / "merged", d / "model"):
        if c.exists():
            merged = c
            break
    if merged is None:
        raise SystemExit(f"route: {d.name} has no trained model yet (training still running? check: gpuless runs)")
    cfg = json.loads((d / "config.json").read_text())
    tok = AutoTokenizer.from_pretrained(str(merged))
    model = AutoModelForCausalLM.from_pretrained(str(merged), dtype=torch.float32)
    model.eval()
    _MODEL, _TOK, _CFG, _DIR = model, tok, cfg, d
    return _MODEL, _TOK, _CFG


def route(msg: str, name: str) -> dict:
    import torch
    from gpuless_mcp.bouncer import parse_calls

    model, tok, cfg = load(name)
    prompt = cfg["label_prompt"].replace("{rule}", msg)
    conv = [{"role": "user", "content": prompt}]
    try:
        text = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
    except Exception:
        text = prompt
    t0 = time.time()
    inp = tok(text, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(inputs=inp["input_ids"], attention_mask=inp["attention_mask"],
                             max_new_tokens=120, do_sample=False,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id,
                             eos_token_id=tok.eos_token_id)
    raw = tok.decode(out[0][len(inp["input_ids"][0]):], skip_special_tokens=True).strip()
    calls = parse_calls(raw)
    res = {"calls": calls or [], "ms": int((time.time() - t0) * 1000), "model": cfg.get("name", "forge")}
    if calls is None:
        res["error"] = "model output was not valid JSON"
        res["raw"] = raw[:200]
    return res
