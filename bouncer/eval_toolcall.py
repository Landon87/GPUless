"""eval_toolcall.py — honest metrics for the tool-call router.

Metrics: valid_json %, tool-sequence match %, exact-call match %.
Exact = normalized full JSON equality (call order, keys, arg values).

Runs from either layout:
  * repo checkout:   cd bouncer && python3 eval_toolcall.py router_toolcall_v2
  * release folder:  cd hf-release && python3 eval_toolcall.py router_toolcall_v2
(when run from the repo, weights are also found under ../hf-release/).

Exit code: 0 when metrics pass the gate thresholds (env EVAL_MIN_VALID /
EVAL_MIN_TOOLSEQ, defaults 0.90 / 0.85) — usable as a regression gate.
"""
import json, os, sys, time, warnings, pathlib, torch
warnings.filterwarnings("ignore")
from transformers import AutoTokenizer

HERE = pathlib.Path(__file__).resolve().parent
try:
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
except ImportError:  # release folder: flat files next to this script
    sys.path.insert(0, str(HERE))
    from model_minimind import MiniMindConfig, MiniMindForCausalLM

HID, LAY, DEV = 768, 8, "cpu"


def _find(*cands, what=""):
    for c in cands:
        p = pathlib.Path(c)
        if p.exists():
            return p
    raise SystemExit(f"eval_toolcall: cannot find {what or 'file'} (tried: {', '.join(map(str, cands))})")


_CFG_PATH = os.environ.get("CONFIG_PATH")
CFG = json.loads(
    pathlib.Path(_CFG_PATH).read_text() if _CFG_PATH else
    _find("distill/config_toolcall.json", HERE / "distill/config_toolcall.json",
          HERE / "config_toolcall.json", what="config_toolcall.json").read_text()
)
LABELS = [l.lower() for l in CFG["labels"]]
LP = CFG["label_prompt"].replace("{labels}", "|".join(LABELS))
GOLD = pathlib.Path(os.environ.get("GOLD_PATH") or _find(
    "distill/data/toolcall_gold.jsonl", HERE / "distill/data/toolcall_gold.jsonl",
    HERE / "toolcall_gold.jsonl", what="toolcall_gold.jsonl"))
TOKDIR = str(_find("model", HERE / "model", HERE, what="tokenizer dir"))
WDIR = os.environ.get("WEIGHTS_DIR", "")  # score weights living outside the repo


def load(weight):
    tok = AutoTokenizer.from_pretrained(TOKDIR)
    wpath = _find(*([f"{WDIR}/{weight}_{HID}.pth"] if WDIR else []),
                  f"out/{weight}_{HID}.pth", HERE / f"out/{weight}_{HID}.pth",
                  HERE / f"{weight}_{HID}.pth", HERE / "hf-release" / f"{weight}_{HID}.pth",
                  what=f"weights {weight}_{HID}.pth")
    m = MiniMindForCausalLM(MiniMindConfig(hidden_size=HID, num_hidden_layers=LAY))
    m.load_state_dict(torch.load(wpath, map_location=DEV), strict=True)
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
    return [{"t": str(c.get("t", "")).lower().strip(),
             "a": {str(k): v for k, v in sorted(c.get("a", {}).items())}} for c in calls]


def main():
    weight = sys.argv[1] if len(sys.argv) > 1 else "router_toolcall_v2"
    rows = [json.loads(l) for l in GOLD.read_text().splitlines() if l.strip()]
    min_valid = float(os.environ.get("EVAL_MIN_VALID", "0.90"))
    min_tool = float(os.environ.get("EVAL_MIN_TOOLSEQ", "0.85"))

    if weight == "all":
        sys.exit(sweep(rows, min_valid, min_tool))

    n = len(rows)
    model, tok = load(weight)
    t_start = time.time()
    valid = tool_ok = exact = 0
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
        tool_ok += int(t_match)
        exact += int(e_match)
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
    ok = (valid / n) >= min_valid and (tool_ok / n) >= min_tool
    print(f"\ngate: {'PASS' if ok else 'FAIL'} (min valid {min_valid:.0%}, min tool-seq {min_tool:.0%})")
    sys.exit(0 if ok else 1)


def sweep(rows, min_valid, min_tool):
    """Score every toolcall weight on disk and print one table.

    Exists because nothing was gating these at all: a 0%-valid-JSON weight could sit
    in out/ and be picked up by anything that names it.
    """
    wdir = pathlib.Path(WDIR) if WDIR else pathlib.Path("out")
    pats = sorted(wdir.glob(f"*toolcall*_{HID}.pth"))
    if not pats:
        print(f"no *toolcall*_{HID}.pth under {wdir}")
        return 1
    current = os.environ.get("CURRENT_WEIGHT", "router_toolcall_v2")
    results, worst_current = [], True
    for p in pats:
        w = p.name[: -len(f"_{HID}.pth")]
        try:
            model, tok = load(w)
        except Exception as e:
            print(f"  ?? {w}: load failed ({e})")
            results.append((w, 0, 0, 0, len(rows), False))
            continue
        valid = tool_ok = exact = 0
        for r in rows:
            pred = parse_calls(gen(model, tok, r["rule"]))
            if pred is None:
                continue
            valid += 1
            gold, got = norm(r["call"]["calls"]), norm(pred)
            tool_ok += int([c["t"] for c in got] == [c["t"] for c in gold])
            exact += int(got == gold)
        n = len(rows)
        ok = (valid / n) >= min_valid and (tool_ok / n) >= min_tool
        results.append((w, valid, tool_ok, exact, n, ok))
        if w == current:
            worst_current = ok

    print(f"\n=== TOOLCALL WEIGHT SWEEP ({wdir}, n={len(rows)}) ===")
    print(f"{'weight':28} {'valid':>7} {'toolseq':>8} {'exact':>7}  gate")
    for w, v, t, e, n, ok in sorted(results, key=lambda x: -x[2]):
        mark = "PASS" if ok else "FAIL"
        print(f"{w:28} {v/n:6.1%} {t/n:7.1%} {e/n:6.1%}  {mark}"
              + ("   <- current" if w == current else ""))
    bad = [w for w, v, t, e, n, ok in results if not ok]
    print(f"\n{len(bad)} failing: {', '.join(bad) if bad else 'none'}")
    status = {"weights": [{"name": w, "valid": v / n, "toolseq": t / n, "exact": e / n, "pass": ok}
                          for w, v, t, e, n, ok in results],
              "current": current, "current_ok": worst_current, "ts": int(time.time())}
    pathlib.Path(wdir / "toolcall_status.json").write_text(json.dumps(status, indent=1))
    print(f"wrote {wdir/'toolcall_status.json'}")
    return 0 if worst_current else 1


if __name__ == "__main__":
    main()
