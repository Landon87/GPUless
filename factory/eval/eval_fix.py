import subprocess, os, json, glob

print("=== INPUT TREE ===", flush=True)
subprocess.run("find /kaggle/input -maxdepth 4 | head -60", shell=True)

print("=== installing deps ===", flush=True)
subprocess.run(["pip", "install", "-q", "transformers>=4.45", "peft", "accelerate", "datasets"], check=True)
subprocess.run(["pip", "uninstall", "-y", "torchao"], check=False)

SCRIPT = r'''
import json, glob, os, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def parse_calls(txt):
    i, j = txt.find("{"), txt.rfind("}")
    if i == -1 or j <= i: return None
    try: obj = json.loads(txt[i:j+1])
    except Exception: return None
    calls = obj.get("calls")
    if not isinstance(calls, list) or not calls: return None
    if not all(isinstance(c, dict) and isinstance(c.get("t"), str) for c in calls): return None
    return [str(c["t"]).lower().strip() for c in calls]

def gold_of(r):
    try:
        return [str(c["t"]).lower().strip() for c in json.loads(r["conversations"][1]["content"])["calls"]]
    except Exception:
        return None

EVAL = glob.glob("/kaggle/input/**/eval_toolcall55.jsonl", recursive=True)[0]
rows = [json.loads(l) for l in open(EVAL) if l.strip()]
print("eval rows:", len(rows))

MODELS = []
for pat in ["/kaggle/input/**/qwen05b-lora-merged", "/kaggle/input/**/qwen15b-lora-merged"]:
    for cand in sorted(glob.glob(pat, recursive=True)):
        if cand not in MODELS: MODELS.append(cand)
print("models found:", MODELS)

for mpath in MODELS:
    print("=" * 60, flush=True)
    print("MODEL:", mpath, flush=True)
    tok = AutoTokenizer.from_pretrained(mpath)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(mpath, dtype=torch.bfloat16, device_map="auto")
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(mpath, torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()
    ok = tot = shown = 0
    for r in rows:
        gold = gold_of(r)
        if gold is None: continue
        conv0 = r["conversations"][0]
        prompt = tok.apply_chat_template([conv0], tokenize=False, add_generation_prompt=True)
        inp = tok(prompt, return_tensors="pt", truncation=True, max_length=640).to(model.device)
        out = model.generate(**inp, max_new_tokens=160, do_sample=False,
                             pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        txt = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        pred = parse_calls(txt)
        tot += 1
        ok += (pred == gold)
        if shown < 3:
            print("case", tot, "| gold:", gold, "| pred:", pred, "| raw:", repr(txt[:200]), flush=True)
            shown += 1
    acc = ok / tot if tot else 0.0
    name = os.path.basename(mpath)
    print(f"[RESULT] {name}: {ok}/{tot} = {acc:.1%}", flush=True)
    json.dump({"model": name, "ok": ok, "n": tot, "acc": acc}, open(f"/kaggle/working/result_{name}.json", "w"))

print("EVAL DONE", flush=True)
'''
open("/kaggle/working/eval_fix.py", "w").write(SCRIPT)
subprocess.run(["python", "/kaggle/working/eval_fix.py"], check=True)
print("ALL DONE", flush=True)
