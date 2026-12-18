import subprocess
import glob
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

print("=== INPUT TREE ===", flush=True)
subprocess.run("find /kaggle/input -maxdepth 3 | head -40", shell=True)

SFT = (glob.glob("/kaggle/input/**/sft_toolcall.jsonl", recursive=True) or [None])[0]
EVAL = (glob.glob("/kaggle/input/**/eval_toolcall55.jsonl", recursive=True) or [None])[0]
print("SFT:", SFT, "| EVAL:", EVAL, flush=True)
if not SFT or not EVAL:
    raise SystemExit("data files not found in /kaggle/input")

TRAINER = r'''
import argparse, json, os, re, time, random
import torch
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


def parse_calls(txt):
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
    return [str(c["t"]).lower().strip() for c in calls]


def evaluate(model, tok, eval_path):
    rows = [json.loads(l) for l in open(eval_path) if l.strip()]
    model.eval()
    correct = total = 0
    for r in rows:
        try:
            gold = [str(c["t"]).lower().strip() for c in json.loads(r["conversations"][1]["content"])["calls"]]
        except Exception:
            continue
        prompt = tok.apply_chat_template([r["conversations"][0]], tokenize=False, add_generation_prompt=True)
        inp = tok(prompt, return_tensors="pt", truncation=True, max_length=640).to(model.device)
        out = model.generate(**inp, max_new_tokens=160, do_sample=False,
                             pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        txt = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        total += 1
        correct += bool(parse_calls(txt) == gold)
    model.train()
    return correct / total if total else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--max_len", type=int, default=640)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.bfloat16 if (dev == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"[env] device={dev} dtype={dt} base={args.base}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dm = "auto" if dev == "cuda" else "cpu"
    try:
        model = AutoModelForCausalLM.from_pretrained(args.base, dtype=dt, device_map=dm)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=dt, device_map=dm)
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    model = get_peft_model(model, lora)
    model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.config.use_cache = False
    model.print_trainable_parameters()

    ds = ConvDS(args.data, tok, args.max_len)
    print(f"[data] {len(ds)} train examples", flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    model.train()
    step, t0 = 0, time.time()
    for ep in range(args.epochs):
        idx = list(range(len(ds)))
        random.shuffle(idx)
        for i in range(0, len(idx), args.batch):
            batch = [ds[j] for j in idx[i:i + args.batch]]
            out = model(input_ids=torch.stack([b["input_ids"] for b in batch]).to(dev),
                        attention_mask=torch.stack([b["attention_mask"] for b in batch]).to(dev),
                        labels=torch.stack([b["labels"] for b in batch]).to(dev))
            (out.loss / args.accum).backward()
            if (i // args.batch + 1) % args.accum == 0:
                opt.step()
                opt.zero_grad(set_to_none=True)
            step += 1
            if step % 20 == 0:
                print(f"  ep{ep+1} step{step} loss {out.loss.item():.4f} ({time.time()-t0:.0f}s)", flush=True)

    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print(f"[saved] adapter -> {args.out}", flush=True)

    acc = evaluate(model, tok, args.eval)
    print(f"[eval] toolcall holdout accuracy: {acc:.1%}", flush=True)
    json.dump({"accuracy": acc}, open(f"{args.out}/eval.json", "w"))

    merged = f"{args.out}-merged"
    model.merge_and_unload().save_pretrained(merged, safe_serialization=True)
    tok.save_pretrained(merged)
    print(f"[saved] merged -> {merged}", flush=True)


if __name__ == "__main__":
    main()
'''

with open("/kaggle/working/train_toolcall.py", "w") as f:
    f.write(TRAINER)

print("=== installing deps ===", flush=True)
subprocess.run(["pip", "install", "-q", "transformers>=4.45", "peft", "accelerate", "datasets"], check=True)
subprocess.run(["pip", "uninstall", "-y", "torchao"], check=False)  # Kaggle ships 0.10, peft demands >=0.16

RUNS = [
    ("Qwen/Qwen2.5-0.5B-Instruct", "qwen05b"),
    ("Qwen/Qwen2.5-1.5B-Instruct", "qwen15b"),
]
for base, tag in RUNS:
    cmd = ["python", "/kaggle/working/train_toolcall.py",
           "--data", SFT, "--eval", EVAL, "--base", base,
           "--epochs", "3", "--batch", "4", "--accum", "2", "--max_len", "512",
           "--out", f"/kaggle/working/{tag}-lora"]
    print("=== RUN:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)

print("=== EVAL SUMMARY ===", flush=True)
for f in sorted(glob.glob("/kaggle/working/*/eval.json")):
    print(f, "->", open(f).read(), flush=True)
print("=== SIZE ===", flush=True)
subprocess.run("du -sh /kaggle/working/*", shell=True)
print("DONE", flush=True)
