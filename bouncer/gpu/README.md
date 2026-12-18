# Train Qwen2.5-1.5B on a free GPU (Kaggle / Colab)

Your CPU is fast for a 64M model but can't train a 1.5B. This runs the **exact same pipeline** on a free GPU.

## Files
- `train_gpu.py` — the trainer (LoRA + eval + merge/export)
- `sft.jsonl` — training data (MiniMind `conversations` format)
- `eval.jsonl` — holdout set

## Option 1 — Kaggle (recommended, 30 h/week free)
1. kaggle.com → **Create → Notebook** → right panel: **Accelerator = GPU T4 ×2**, **Internet = On**.
2. Upload `sft.jsonl` + `eval.jsonl` + `train_gpu.py` (via **Add Data → Upload** or the file panel).
3. Cell 1 — install:
   ```bash
   pip install -q "transformers>=4.45" peft accelerate datasets
   ```
4. Cell 2 — train:
   ```bash
   python train_gpu.py --data sft.jsonl --eval eval.jsonl --base Qwen/Qwen2.5-1.5B-Instruct --epochs 3 --batch 8
   ```
   Expect **~2–5 min** for 1.5B.
5. Download the outputs: `qwen-kalshi-lora/` (adapter) and `qwen-kalshi-lora-merged/` (full model).

## Option 2 — Google Colab
Same, but: **Runtime → Change runtime type → T4 GPU**, then `!pip install ...` and `!python train_gpu.py ...`.

## Bigger base = better model (just change `--base`)
| Base | VRAM (T4 16GB) | Use |
|---|---|---|
| `Qwen/Qwen2.5-1.5B-Instruct` | ~6 GB | fast, good |
| `Qwen/Qwen2.5-3B-Instruct` | ~10 GB | stronger |
| `Qwen/Qwen2.5-7B-Instruct` | needs 4-bit | best free-GPU option (add `--load_in_4bit`) |

## Bring it home → run in Ollama
On your Dell, convert the merged model to GGUF and import:
```bash
git clone https://github.com/ggerganov/llama.cpp && cd llama.cpp && pip install -r requirements.txt
python convert_hf_to_gguf.py /path/to/qwen-kalshi-lora-merged --outfile qwen-kalshi.gguf --outtype q8_0
# then, with an Ollama Modelfile:  FROM ./qwen-kalshi.gguf
ollama create qwen-kalshi -f Modelfile
ollama run qwen-kalshi
```

Run any local inference under the low-priority wrapper so it never freezes the box:
```bash
~/.openclaw/workspace/bin/lowprio ollama run qwen-kalshi
```
