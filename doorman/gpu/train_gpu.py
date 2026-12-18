#!/usr/bin/env python3
"""train_gpu.py — LoRA fine-tune Qwen2.5 on a FREE GPU (Kaggle / Colab).

Self-contained: installs nothing (assumes the deps cell ran), loads data, LoRA-trains,
evaluates on a holdout, and exports (a) the LoRA adapter, (b) a merged model, (c) GGUF.

Deps (run once):
  pip install -q "transformers>=4.45" peft accelerate datasets

Usage:
  python train_gpu.py --data sft.jsonl --eval eval.jsonl --base Qwen/Qwen2.5-1.5B-Instruct --epochs 3
"""
import argparse, json, os, re, time, pathlib, random, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset


class ConvDS(Dataset):
    def __init__(self, path, tok, max_len):
        self.rows = [json.loads(l) for l in open(path) if l.strip()]
        self.tok, self.max_len = tok, max_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        text = self.tok.apply_chat_template(self.rows[i]["conversations"], tokenize=False,
                                            add_generation_prompt=False)
        enc = self.tok(text, truncation=True, max_length=self.max_len, padding="max_length", return_tensors="pt")
        ids = enc["input_ids"][0]
        labels = ids.clone()
        labels[enc["attention_mask"][0] == 0] = -100
        return {"input_ids": ids, "attention_mask": enc["attention_mask"][0], "labels": labels}


def evaluate(model, tok, eval_path):
    rows = [json.loads(l) for l in open(eval_path) if l.strip()]
    model.eval()
    correct = 0
    for r in rows:
        gold = json.loads(r["conversations"][1]["content"])["label"]
        inp = tok(r["conversations"][0]["content"], return_tensors="pt").to(model.device)
        out = model.generate(**inp, max_new_tokens=32, do_sample=False,
                             pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        txt = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        m = re.search(r'"label"\s*:\s*"?(tradable|ambiguous)', txt, re.I)
        correct += bool(m and m.group(1).lower() == gold)
    model.train()
    return correct / len(rows) if rows else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="sft.jsonl")
    ap.add_argument("--eval", default="eval.jsonl")
    ap.add_argument("--base", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max_len", type=int, default=384)
    ap.add_argument("--out", default="qwen-kalshi-lora")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.bfloat16 if (dev == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"[env] device={dev} dtype={dt}")
    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=dt, device_map=dev)
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    ds = ConvDS(args.data, tok, args.max_len)
    print(f"[data] {len(ds)} train examples")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    model.train()
    step, t0 = 0, time.time()
    for ep in range(args.epochs):
        idx = list(range(len(ds))); random.shuffle(idx)
        for i in range(0, len(idx), args.batch):
            batch = [ds[j] for j in idx[i:i + args.batch]]
            out = model(input_ids=torch.stack([b["input_ids"] for b in batch]).to(dev),
                        attention_mask=torch.stack([b["attention_mask"] for b in batch]).to(dev),
                        labels=torch.stack([b["labels"] for b in batch]).to(dev))
            (out.loss / args.accum).backward()
            if (i // args.batch + 1) % args.accum == 0:
                opt.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0:
                print(f"  ep{ep+1} step{step} loss {out.loss.item():.4f} ({time.time()-t0:.0f}s)")

    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out); tok.save_pretrained(args.out)
    print(f"[saved] LoRA adapter -> {args.out}")

    if os.path.exists(args.eval):
        acc = evaluate(model, tok, args.eval)
        print(f"[eval] holdout accuracy: {acc:.1%}")
        json.dump({"accuracy": acc}, open(f"{args.out}/eval.json", "w"))

    # merge for deployment
    merged = f"{args.out}-merged"
    model.merge_and_unload().save_pretrained(merged, safe_serialization=True)
    tok.save_pretrained(merged)
    print(f"[saved] merged model -> {merged}")
    print("NEXT: convert to GGUF for Ollama  (see gpu/README.md)")


if __name__ == "__main__":
    main()
