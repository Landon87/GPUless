<div align="center">

<img src="assets/hero.svg" alt="GPUless — small models, own hardware, no bills" width="820">

**The model factory for ordinary computers.**

[![GitHub stars](https://img.shields.io/github/stars/Landon87/GPUless?style=flat-square&labelColor=0b0f0b&color=ffd400)](https://github.com/Landon87/GPUless/stargazers)
[![Last commit](https://img.shields.io/github/last-commit/Landon87/GPUless?style=flat-square&labelColor=0b0f0b&color=ffd400)](https://github.com/Landon87/GPUless/commits/main)
[![PyPI gpuless](https://img.shields.io/pypi/v/gpuless?style=flat-square&label=gpuless&labelColor=0b0f0b&color=ffd400)](https://pypi.org/project/gpuless/)
[![PyPI gpuless-mcp](https://img.shields.io/pypi/v/gpuless-mcp?style=flat-square&label=gpuless-mcp&labelColor=0b0f0b&color=ffd400)](https://pypi.org/project/gpuless-mcp/)
[![License: MIT](https://img.shields.io/badge/license-MIT-ffd400?style=flat-square&labelColor=0b0f0b)](LICENSE)
[![GPU required: no](https://img.shields.io/badge/GPU%20required-no-ffd400?style=flat-square&labelColor=0b0f0b)](#the-wall)
[![MCP ready](https://img.shields.io/badge/MCP-gpuless--mcp-ffd400?style=flat-square&labelColor=0b0f0b)](#quickstart)
[![Teacher: Groq](https://img.shields.io/badge/teacher-groq-ffd400?style=flat-square&labelColor=0b0f0b)](https://console.groq.com)
[![Burst: Kaggle](https://img.shields.io/badge/burst-kaggle%20·%20free-ffd400?style=flat-square&labelColor=0b0f0b)](https://www.kaggle.com)

`uvx gpuless-mcp` — give any agent a brain that lives on your desk.

</div>

---

## The wall

You want a little AI that is **yours**. Private. Instant. Cheap as electricity. It knows *your* domain, *your* commands, *your* data.

Then you look at your options, and every one has a tax attached:

| The obvious path | The tax |
|---|---|
| Run a big local model | A $1,000+ GPU — or 40-second answers on CPU |
| Call a cloud API | Your data leaves the house; the meter runs forever; it never really learns *you* |
| Fine-tune something | Rent a GPU, build an ML pipeline, babysit it, repeat forever |
| Do nothing | The idea stays an idea |

**The false choice:** everyone acts like you need a datacenter or a credit card to own your AI.

We disagree.

## Who this is for

- 🖥️ **You have a boring PC and a cool idea** — and no GPU.
- 🔒 **Your data can't leave the building** — clinic, law office, small business, homelab.
- 🤖 **You route 50,000 tool calls a day** — and you're tired of paying per token for what is, honestly, a classification problem.
- 🌱 **You hate subscriptions** — as a lifestyle.

## The solution

GPUless turns your ordinary PC into a **model factory**:

1. **Train a specialist** — 64M–1.5B params, on your own data, in ~20 minutes. $0.
2. **Serve it locally** — sub-second answers, offline, forever. $0.
3. **It retrains itself while you sleep** — nightly self-distillation with an eval gate and automatic rollback. $0.
4. **Outgrew the CPU?** Burst to **Kaggle's free GPU**, then bring the model home. Still $0.
5. **Bring your own tools** — your names, your schemas, your list. One command: `gpuless forge --tools tools.json`. The factory learns *yours*, not just ours.

> **Proof it works:** our first model, **Bouncer** — a 64M tool-router — hits **97.5% tool-sequence accuracy** and serves in under a second. Trained in 21 minutes. On a refurbished office PC. At 2 AM. While its owner slept.
>
> **Receipts in this repo:** [`bouncer/`](bouncer/) — the pipeline, the gold set, and a CPU eval that reproduces **39/40 = 97.5% tool-sequence** (95% exact). Weights: [Hugging Face](https://huggingface.co/LandonDepaul/bouncer-64m). Re-run it yourself in ~30 s.

<div align="center">

**One screen, the whole product — real output from the 64M router:**

<img src="assets/demo.svg" alt="gpuless route — live demo" width="820">

</div>

## The receipts

```
params      64M            (132 MB on disk)
accuracy    97.5%          tool-sequence match, 13-tool suite
latency     0.4–0.7 s      local, CPU-only
retrain     21 min         full cycle, on CPU
cost        $0             no GPU hours owned or rented
hardware    a refurbished office PC — 16 GB RAM, no GPU
```

_Larger 18-tool build on free Kaggle GPU: results landing this week._

## vs. the alternatives

|  | Cloud API | Big local LLM | Rent-a-GPU | **GPUless** |
|---|---|---|---|---|
| Upfront hardware | none | **$1k–30k GPU** | none | **$0 — any PC** |
| Monthly cost | $/token forever | electricity | $0.50–3/hr | **$0** |
| Your data | leaves your machine | stays | leaves | **stays** |
| Latency | network-bound | 10–60 s on CPU | network-bound | **sub-second** |
| Learns your domain | prompt-hacking | no | expensive retrains | **nightly retrains** |
| Works offline | ❌ | ✅ | ❌ | **✅** |
| Rate limits / quotas | yes | no | credits | **none locally** (+ free burst) |
| Time to first working model | minutes | hours–days | hours + $$ | **~20 minutes** |

## Quickstart

> ✅ **Both packages are live on PyPI:** `pip install gpuless` (the CLI — setup / route / train / serve) and `uvx gpuless-mcp` (the agent brain). Every install below is one command: no GPU, no Docker, no cloud account.

**Layer 1 — give any agent a GPUless brain (30 seconds):**

```bash
uvx gpuless-mcp        # MCP server — Claude Desktop, OpenClaw, Cursor, anything
```

Needs only [`uv`](https://docs.astral.sh/uv/) — a one-line install. `uvx` fetches the server and its dependencies by itself; model weights download on first use. Everything then runs locally and offline.

**Layer 2 — train a router for your own tools:** *(live now)*

```bash
pip install "gpuless[all]"     # + torch/transformers/peft (~2 GB, one time)
gpuless new-tools              # writes tools.json with 12 example tools — edit to match yours
gpuless forge --tools tools.json --name my-router
gpuless route --model my-router "text my sister that I'm running late"
```

Needs Python 3.10+ and pip. `forge` writes training examples with a Groq teacher, LoRA-trains
on your CPU, scores a holdout, and registers the result — a 4-tool router with 64 samples
takes about 2 minutes on a 2020-era desktop. Nothing leaves the machine except the teacher
prompts, and `--dry-run` stops before training if you just want to inspect the data.

> The shipped `bouncer-64m` is trained on **the author's** tool suite (scanner, camera,
trades, banking). It is a demo, not a universal router — `forge` is how you get one that
knows *your* tools. `gpuless models` shows what you have and which are trained.

**Layer 3 — download a brain:**

Weights on HuggingFace: the fp32 checkpoint (CPU-ready — runs in PyTorch today, see the model card), plus tokenizer, code and eval. GGUF / merged / LoRA exports are next; serve a GGUF with [Ollama](https://ollama.com) or llama.cpp once exported.

## How it works

```
your data ──► factory (CPU) ──► tiny specialist ──► local server ──► your agent
                  ▲                                     │
                  └──── nightly retrain + eval gate ◄───┘
                        (keep if better, rollback if not)
```

1. **Collect** — your examples. Dozens are enough to start.
2. **Distill** — a teacher model generates and labels training data (or use your own logs).
3. **Train** — CPU-friendly. ~20 minutes. No CUDA anywhere.
4. **Gate** — the new model must beat the old one on held-out tests, or it's rolled back.
5. **Serve** — OpenAI-compatible. Your whole stack already speaks it.

### The parts, up close

| Part | What it is | What it actually does |
|---|---|---|
| **Bouncer** | A 64M model · 132 MB | Reads messy human text → outputs exact tool calls. The demo above is live Bouncer output. |
| **`gpuless`** | Python CLI + library | The factory: builds datasets, distills, trains, evaluates, exports. ~20 min per run, CPU only. |
| **`gpuless-mcp`** | MCP server | Lets any agent — Claude, Cursor, OpenClaw — call the specialist locally. No cloud round-trip. |
| **Teacher** | Any big LLM · Groq by default | Labels raw text into training pairs. Skip it and use your own logs if you prefer. |
| **Nightshift** | The nightly loop | Harvests fresh data → retrains → eval-gates → promotes winners or rolls back. |
| **Burst** | Kaggle's free GPU | When a job outgrows the CPU: the factory builds a Kaggle kernel, trains free, brings the model home. |

### Free accounts you'll want

- **[Groq](https://console.groq.com)** — the default teacher for distillation. Generous free tier, no card.
- **[Kaggle](https://www.kaggle.com)** — the free GPU for bursts. Optional if you stay at 64M.
- **[Hugging Face](https://huggingface.co)** — where models get published and downloaded.
- **[Ollama](https://ollama.com)** — one-line local serving, any machine.

## Nightshift 🌙

The part everyone else requires a GPU farm for: **nightly self-improvement on a plain CPU.**

Every night at 2 AM, the loop runs on its own:

1. **Harvest** — collect fresh input from your real logs.
2. **Label** — the teacher turns it into training data.
3. **Retrain** — one full pass on CPU (~20 minutes).
4. **Gate** — held-out tests decide: beat the current model, or get archived.
5. **Promote** — only winners ship. You wake up to a model that got better while you slept.

## FAQ

<details>
<summary><b>Is this a chatbot?</b></summary>

No. It's task-specialists — routers, classifiers, extractors. For chat, keep your favorite model. For the 80% of agent traffic that's *classification*, use something that costs nothing and answers in under a second.

</details>

<details>
<summary><b>Why not just run a 7B?</b></summary>

On CPU that's 10–60 s per answer and 4–8 GB of RAM. A 64M specialist answers in under a second at 132 MB. Narrow tasks don't need a generalist.

</details>

<details>
<summary><b>Why not just use a cloud API?</b></summary>

Great option — if your data can leave, your volume is low, and you enjoy meters. GPUless is for when any of those is false.

</details>

<details>
<summary><b>Do I need Kaggle?</b></summary>

No. Kaggle is the optional escape hatch when a job outgrows CPU. Core stack is 100% local.

</details>

<details>
<summary><b>Does it really work?</b></summary>

See *The receipts* above. Reproducible, eval numbers included, selftest-driven.

</details>

## Roadmap

- [x] Bouncer 64M tool-router — 97.5%, production
- [x] `gpuless-mcp` on PyPI → https://pypi.org/project/gpuless-mcp/ (MCP registry: pending)
- [ ] 18-tool expansion (free-GPU burst build)
- [ ] More specialists: extractor, intent, voice-forms
- [ ] Nightshift as a first-class command

## Credits

Built at 2 AM — on a refurbished office PC.

Powered by free tiers: [Groq](https://console.groq.com) · [Kaggle](https://www.kaggle.com) · [Hugging Face](https://huggingface.co) · [Ollama](https://ollama.com)

<div align="center">

<img src="assets/logo.png" alt="GPUless — no GPU required" width="360">

**No GPU was harmed in the making of this project.**

</div>
