# Bouncer — the 64M tool router

Bouncer is our first specialist: a **64M-parameter** router (MiniMind architecture — 8 layers × 768 hidden) that maps messy human text to exact tool calls. It runs on CPU at ~0.6 s/message, needs no GPU, and is small enough (~137 MB fp32) to ship inside an app.

Built on [MiniMind](https://github.com/jingyaogong/minimind) (**Apache-2.0** — model code + tokenizer in `model/`; attribution required).

## Verified results (2026-12-18, CPU)

| Metric | Score |
|---|---|
| valid JSON | **39/40 = 97.5%** |
| tool-sequence match | **39/40 = 97.5%** |
| exact-call match | **38/40 = 95.0%** |

Weights: `router_toolcall_v2_768.pth` · gold set: `distill/data/toolcall_gold.jsonl` (40 examples, 13-tool suite) · greedy decoding · ~0.7 s/msg.

**Reproduce** (~30 s on CPU):

```bash
cd bouncer
# weights (137 MB — not in git); fetch from the Hugging Face release:
hf download LandonDepaul/bouncer-64m router_toolcall_v2_768.pth --local-dir out
python3 eval_toolcall.py router_toolcall_v2
```

**Audit every weight on disk** — this is the regression gate, and it exits non-zero if
the current checkpoint fails:

```bash
cd bouncer
WEIGHTS_DIR=~/.openclaw/workspace/minimind/out python3 eval_toolcall.py all
```

It prints a PASS/FAIL table and writes `toolcall_status.json` next to the weights.
`bin/bouncer.py` refuses to load any weight recorded as failing there.

> ⚠️ Three older candidates fail: `router_toolcall` (70% valid / 45% tool-seq),
> `v3` (75% / 32%), `v3b` (0% / 0%). Kept for forensics, not for use.
>
> `nightshift_cand` is **not comparable** — Nightshift trains the *intent* model
> (`{"label","why"}`, the one `routerd` serves), not the toolcall model, so it scores
> 0% against `toolcall_gold.jsonl` by design rather than by regression. Comparing the
> two was a measurement error on our side, not a gate failure.

## How it was built

1. **Dataset** (`distill/build_dataset.py`): sample terse user messages → teacher model (`gpt-oss-120b`) labels the correct tool call(s) → verify (`distill/`) → split train/holdout (`make_split.py`). `distill/data/stats.json`: 580 kept / 528 train / 52 holdout, 13 labels.
2. **Train**: MiniMind 768-dim (64M) SFT on the toolcall set. Whole cycle ≈ 20 min on a decent machine.
3. **Gate** (`gate.py`): self-consistency sampling (N=5, temp 0.9), agreement as confidence → basis for routing "unknown".
4. **Eval** (`eval_toolcall.py`): valid JSON %, tool-sequence match %, exact-call match %.

## Why 64M beats a bigger model here

Tool routing is classification with a tiny label space. The specialist answers in ~0.6 s on CPU at 137 MB; a 7B generalist needs 10–60 s and 4–8 GB of RAM. Narrow tasks don't need a generalist.

## Weights

**Hugging Face:** [`LandonDepaul/bouncer-64m`](https://huggingface.co/LandonDepaul/bouncer-64m) — model card, quickstart, same eval.

```bash
hf download LandonDepaul/bouncer-64m --local-dir bouncer-64m
```

## Provenance & licensing

- Model code + tokenizer from [MiniMind](https://github.com/jingyaogong/minimind) — **Apache-2.0**, attribution required.
- Weights are fine-tuned from MiniMind (Apache-2.0); MiniMind discloses that some of its training-data components carry **CC-BY-NC (non-commercial)** terms — review upstream licensing before commercial deployment.
