"""eval_toolcall.py — honest metrics for the tool-call router.

Metrics: valid_json %, tool-sequence match %, exact-call match %.
Exact = normalized full JSON equality (call order, keys, arg values).
"""
import json, os, re, sys, time, warnings, pathlib, torch
warnings.filterwarnings("ignore")
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

HID, LAY, DEV = 768, 8, "cpu"
CFG = json.loads(pathlib.Path("distill/config_toolcall.json").read_text())
LABELS = [l.lower() for l in CFG["labels"]]
LP = CFG["label_prompt"].replace("{labels}", "|".join(LABELS))
GOLD = pathlib.Path(os.environ.get("GOLD_PATH", "distill/data/toolcall_gold.jsonl"))


def load(weight):
    tok = AutoTokenizer.from_pretrained("model")
    m = MiniMindForCausalLM(MiniMindConfig(hidden_size=HID, num_hidden_layers=LAY))
    m.load_state_dict(torch.load(f"out/{weight}_{HID}.pth", map_location=DEV), strict=True)
    return m.eval().to(DEV), tok


def gen(model, tok, msg):
    conv = [{"role": "user", "content": LP.replace("{rule}", msg)}]
    text = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True, open_thinking=False)
    inp = tok(text, return_tensors="pt").to(DEV)
    out = model.generate(inputs=inp["input_ids"], attention_mask=inp["attention_mask"],
                         max_new_tokens=120, do_sample=False,
                         pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    return tok.decode(out[0][len(inp["input_ids"][0]):], skip_special_tokens=True).strip()


def parse_calls(txt):
    i, j = txt.find("{"), txt.rfind("}")
    if i == -1 or j <= i:
        return None
    try:
        obj = json.loads(txt[i:j + 1])
    except Exception:
        return None
    calls = obj.get("calls")
    if not isinstance(calls, list):
        return None
    for c in calls:
        if not isinstance(c, dict) or not isinstance(c.get("t"), str):
            return None
        c.setdefault("a", {})
        if not isinstance(c["a"], dict):
            return None
    return calls


def norm(calls):
    return [{"t": str(c.get("t", "")).lower().strip(), "a": {str(k): v for k, v in sorted(c.get("a", {}).items())}} for c in calls]


def main():
    weight = sys.argv[1] if len(sys.argv) > 1 else "router_toolcall"
    rows = [json.loads(l) for l in GOLD.read_text().splitlines() if l.strip()]
    model, tok = load(weight)
    n = len(rows)
    valid = tool_ok = exact = 0
    t_start = time.time()
    fails = []
    for r in rows:
        raw = gen(model, tok, r["rule"])
        pred = parse_calls(raw)
        if pred is None:
            fails.append((r["rule"], "PARSE_FAIL", raw[:80]))
            continue
        valid += 1
        gold = norm(r["call"]["calls"])
        got = norm(pred)
        t_match = [c["t"] for c in got] == [c["t"] for c in gold]
        e_match = got == gold
        tool_ok += t_match
        exact += e_match
        if not t_match:
            fails.append((r["rule"], f"gold={[c['t'] for c in gold]} pred={[c['t'] for c in got]}", ""))
        elif not e_match:
            fails.append((r["rule"], f"ARGS gold={gold} pred={got}", ""))
    dt = time.time() - t_start
    print(f"\n=== TOOLCALL EVAL weight={weight} n={n} ({dt:.0f}s, {dt/n:.2f}s/msg) ===")
    print(f"valid JSON:      {valid}/{n} = {valid/n:.1%}")
    print(f"tool-seq match:  {tool_ok}/{n} = {tool_ok/n:.1%}")
    print(f"exact call:      {exact}/{n} = {exact/n:.1%}")
    if fails:
        print("\nfails:")
        for f in fails[:20]:
            print(f"  {f[0][:55]!r:58} {f[1]}")


if __name__ == "__main__":
    main()
