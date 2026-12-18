"""gate.py — confidence gate for the router: self-consistency sampling + calibration.

Runs the gold set N times per message (temperature sampling), takes the majority
label and its agreement fraction as confidence. Reports the coverage/accuracy
tradeoff curve so we can pick a routing threshold.
"""
import json, re, sys, time, warnings, pathlib, torch
from collections import Counter
warnings.filterwarnings("ignore")
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

HID, LAY, DEV = 768, 8, "cpu"
CFG = json.loads(pathlib.Path("distill/config_router.json").read_text())
LABELS = [l.lower() for l in CFG["labels"]]
LP = CFG["label_prompt"].replace("{labels}", "|".join(LABELS))
GOLD = pathlib.Path("distill/data/router_gold_eval.jsonl")
_L = re.compile(r'"label"\s*:\s*"\s*(' + "|".join(re.escape(x) for x in LABELS) + ')', re.I)
N_SAMPLES = int(sys.argv[2]) if len(sys.argv) > 2 else 5


def load(weight):
    tok = AutoTokenizer.from_pretrained("model")
    m = MiniMindForCausalLM(MiniMindConfig(hidden_size=HID, num_hidden_layers=LAY))
    m.load_state_dict(torch.load(f"out/{weight}_{HID}.pth", map_location=DEV), strict=True)
    return m.eval().to(DEV), tok


def sample(model, tok, msg, n=N_SAMPLES, temp=0.9):
    conv = [{"role": "user", "content": LP.replace("{rule}", msg)}]
    text = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True, open_thinking=False)
    inp = tok(text, return_tensors="pt").to(DEV)
    outs = model.generate(
        inputs=inp["input_ids"], attention_mask=inp["attention_mask"],
        max_new_tokens=48, do_sample=True, temperature=temp, top_p=0.95,
        num_return_sequences=n, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
    )
    preds = []
    for o in outs:
        t = tok.decode(o[len(inp["input_ids"][0]):], skip_special_tokens=True)
        m = _L.search(t)
        preds.append(m.group(1).lower() if m else "PARSE_FAIL")
    c = Counter(preds)
    lab, ct = c.most_common(1)[0]
    return lab, ct / n, preds


def main():
    weight = sys.argv[1] if len(sys.argv) > 1 else "router_intent_v2"
    rows = [json.loads(l) for l in GOLD.read_text().splitlines() if l.strip()]
    model, tok = load(weight)
    results = []
    t_start = time.time()
    for r in rows:
        t0 = time.time()
        lab, agree, preds = sample(model, tok, r["rule"])
        dt = time.time() - t0
        results.append({"msg": r["rule"], "gold": r["label"], "pred": lab,
                        "agree": agree, "preds": preds, "sec": round(dt, 2)})
        print(f"{'OK ' if lab == r['label'] else 'ERR'} agree={agree:.1f} gold={r['label']:13} pred={lab:13} ({dt:.1f}s)  {r['rule'][:50]}")
    total = time.time() - t_start
    n = len(results)
    acc_all = sum(1 for x in results if x["pred"] == x["gold"]) / n
    print(f"\n=== GATE EVAL n={n} samples={N_SAMPLES} total={total:.0f}s ({total/n:.1f}s/msg) ===")
    print(f"bare accuracy: {acc_all:.1%}")
    for thr in (0.6, 0.8, 1.0):
        cov = [x for x in results if x["agree"] >= thr]
        if not cov:
            continue
        acc_cov = sum(1 for x in cov if x["pred"] == x["gold"]) / len(cov)
        # effective accuracy if non-covered falls back to a 97%-accurate LLM
        eff = (len(cov) / n) * acc_cov + (1 - len(cov) / n) * 0.97
        print(f"thr={thr:.1f}: coverage={len(cov)/n:.0%}  acc_on_covered={acc_cov:.1%}  eff(97% fallback)={eff:.1%}")
    print("\nuncovered@0.8 (would escalate):")
    for x in results:
        if x["agree"] < 0.8:
            print(f"  agree={x['agree']:.1f} gold={x['gold']:13} pred={x['pred']:13} {x['msg'][:55]}")
    pathlib.Path("distill/data/gate_results.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
