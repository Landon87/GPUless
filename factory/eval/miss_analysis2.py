import json, torch, time
from transformers import AutoModelForCausalLM, AutoTokenizer

EVAL = "/home/wormhole0x/doorman-kaggle/eval_toolcall55.jsonl"
MODEL = "/home/wormhole0x/doorman-out/models/qwen05b-lora-merged"

DEC = json.JSONDecoder()

def parse_calls(txt):
    i = txt.find("{")
    if i == -1: return None
    try:
        obj, _end = DEC.raw_decode(txt[i:])
    except Exception:
        return None
    calls = obj.get("calls")
    if not isinstance(calls, list) or not calls: return None
    if not all(isinstance(c, dict) and isinstance(c.get("t"), str) for c in calls): return None
    return [str(c["t"]).lower().strip() for c in calls]

rows = [json.loads(l) for l in open(EVAL) if l.strip()]
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32, device_map="cpu")
model.eval()
torch.set_num_threads(4)
ok = tot = 0
misses = []
t0 = time.time()
with torch.no_grad():
    for idx, r in enumerate(rows):
        try:
            gold = [str(c["t"]).lower().strip() for c in json.loads(r["conversations"][1]["content"])["calls"]]
        except Exception:
            continue
        prompt = tok.apply_chat_template([r["conversations"][0]], tokenize=False, add_generation_prompt=True)
        inp = tok(prompt, return_tensors="pt", truncation=True, max_length=640)
        out = model.generate(**inp, max_new_tokens=160, do_sample=False,
                             pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        txt = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        pred = parse_calls(txt)
        tot += 1
        if pred == gold:
            ok += 1
        else:
            rule = r["conversations"][0]["content"]
            msg = rule.split("MESSAGE:")[-1].split("Reply")[0].strip() if "MESSAGE:" in rule else rule[-200:]
            misses.append({"i": idx, "msg": msg[:160], "gold": gold, "pred": pred, "raw": txt[:300]})
        if tot % 15 == 0:
            print(f"{tot} done ({time.time()-t0:.0f}s) acc {ok}/{tot}", flush=True)
print(f"FINAL: {ok}/{tot} = {ok/max(tot,1):.1%}", flush=True)
print("REAL MISSES:", flush=True)
for m in misses:
    print(json.dumps(m, ensure_ascii=False), flush=True)
json.dump({"acc": ok / max(tot, 1), "misses": misses},
          open("/home/wormhole0x/doorman-out/miss_analysis2_05b.json", "w"), indent=1)
print("saved", flush=True)
