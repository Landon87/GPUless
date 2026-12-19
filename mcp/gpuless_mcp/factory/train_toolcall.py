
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
        enc = self.tok(text, truncation=True, max_length=self.max_len, return_tensors="pt")
        ids = enc["input_ids"][0]
        labels = ids.clone()
        labels[enc["attention_mask"][0] == 0] = -100
        return {"input_ids": ids, "attention_mask": enc["attention_mask"][0], "labels": labels}


def collate(batch, pad_id):
    """Pad to the longest sequence in THIS batch, not to max_len.
    pad-to-max_len wastes a lot of CPU RAM in activations for no benefit."""
    n = max(len(b["input_ids"]) for b in batch)
    ids, am, lab = [], [], []
    for b in batch:
        pad = n - len(b["input_ids"])
        ids.append(torch.cat([b["input_ids"], torch.full((pad,), pad_id, dtype=b["input_ids"].dtype)]))
        am.append(torch.cat([b["attention_mask"], torch.zeros(pad, dtype=b["attention_mask"].dtype)]))
        lab.append(torch.cat([b["labels"], torch.full((pad,), -100, dtype=b["labels"].dtype)]))
    return torch.stack(ids), torch.stack(am), torch.stack(lab)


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
        # NOTE: must mirror training — wrap the user turn in the chat template.
        prompt = tok.apply_chat_template([r["conversations"][0]], tokenize=False, add_generation_prompt=True)
        inp = tok(prompt, return_tensors="pt").to(model.device)
        out = model.generate(**inp, max_new_tokens=96, do_sample=False,
                             pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        txt = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        total += 1
        correct += bool(parse_calls(txt) == gold)
    model.train()
    return correct / total if total else 0.0


def _load_robust(fn, **kw):
    """from_pretrained with one retry after stripping proxy env vars (proxies that
    block huggingface.co cause 407s on metadata checks). Cached files then load fine."""
    try:
        return fn(**kw)
    except Exception as e:
        msg = str(e)
        if "proxy" not in msg.lower() and "407" not in msg:
            raise
        stripped = [k for k in os.environ if "proxy" in k.lower()]
        for k in stripped:
            os.environ.pop(k)
        print("[env] HF blocked by proxy — retrying without proxy env", flush=True)
        return fn(**kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max_len", type=int, default=640)
    ap.add_argument("--out", required=True)
    ap.add_argument("--grad_ckpt", action="store_true",
                    help="gradient checkpointing: less RAM, ~30%% slower (auto-on for CPU)")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        # CPU: fp16 training is unsupported/very slow on most ops — fp32 is the correct default.
        dt = torch.float32
    print(f"[env] device={dev} dtype={dt} base={args.base}", flush=True)
    try:
        avail = int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) // 1024
        print(f"[env] RAM available: {avail} MB", flush=True)
        if avail < 3500:
            print("[warn] low available RAM — consider --batch 1 --max_len 128, or free memory first", flush=True)
    except Exception:
        pass
    tok = _load_robust(AutoTokenizer.from_pretrained, pretrained_model_name_or_path=args.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        model = _load_robust(AutoModelForCausalLM.from_pretrained, pretrained_model_name_or_path=args.base, dtype=dt)
    except TypeError:  # older transformers
        model = _load_robust(AutoModelForCausalLM.from_pretrained, pretrained_model_name_or_path=args.base, torch_dtype=dt)
    model = model.to(dev)
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    # max_len 0 = auto-fit to the data (a too-small value silently truncates the
    # assistant answer and the model learns garbage; too large wastes RAM).
    max_len = args.max_len
    if max_len <= 0:
        probe = ConvDS(args.data, tok, 100000)
        max_len = max(len(probe[j]["input_ids"]) for j in range(len(probe)))
        max_len = min(640, (max_len + 31) // 32 * 32)
        print(f"[data] auto max_len={max_len} (longest row in tokens)", flush=True)
    args.max_len = max_len
    if dev == "cpu" and not args.grad_ckpt:
        args.grad_ckpt = True
        print("[env] CPU: enabling gradient checkpointing to cut RAM", flush=True)
    if args.grad_ckpt:
        try:
            model.get_base_model().gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.get_base_model().gradient_checkpointing_enable()
        model.config.use_cache = False

    ds = ConvDS(args.data, tok, args.max_len)
    print(f"[data] {len(ds)} train examples", flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    model.train()
    lens = [len(ds[j]["input_ids"]) for j in range(len(ds))]
    step, t0 = 0, time.time()
    for ep in range(args.epochs):
        # sort by length so each batch pads to a tight bound (big RAM win at batch>1)
        order = sorted(range(len(ds)), key=lambda j: lens[j])
        chunks = [order[i:i + args.batch] for i in range(0, len(order), args.batch)]
        random.shuffle(chunks)
        for chunk in chunks:
            ids, am, lab = collate([ds[j] for j in chunk], tok.pad_token_id)
            out = model(input_ids=ids.to(dev), attention_mask=am.to(dev), labels=lab.to(dev))
            out.loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 20 == 0:
                print(f"  ep{ep+1} step{step} loss {out.loss.item():.4f} ({time.time()-t0:.0f}s)", flush=True)

    # checkpointing is training-only; turn it off so merge/save behaves normally
    if args.grad_ckpt:
        try:
            model.get_base_model().gradient_checkpointing_disable()
        except Exception:
            pass
    model.config.use_cache = True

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
