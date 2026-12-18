#!/usr/bin/env python3
"""build_dataset.py — teacher-distillation data builder for MiniMind (v2, REA-hardened).

Pipeline: generate (Groq teacher) -> reject (schema+quality gate) -> dedup -> split -> MiniMind SFT jsonl.

REA skills applied:
  - security-review   : key from env only; no secrets logged; untrusted teacher output validated
  - error-handling    : typed error classes, retry w/ exponential backoff, honor 429 Retry-After,
                        fail loudly on empty result (no silent success)
  - coding-standards  : named constants (no magic numbers), early returns, sanitized inputs
  - python-testing    : pure functions extracted for unit testing (see tests/)

Run:
  python3 build_dataset.py --config config.json --out data --target 500
"""
from __future__ import annotations
import argparse, json, os, re, sys, time, random, pathlib, urllib.request, urllib.error

# ---- constants (coding-standards: no magic numbers) -------------------------
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64)"
REQUEST_TIMEOUT_S = 120
MAX_RETRIES = 4
BASE_BACKOFF_S = 2.0
MAX_BACKOFF_S = 30.0
MAX_TOKENS = 4000
MIN_RULE_LEN = 15
MAX_RULE_LEN = 600
MIN_WHY_WORDS = 3
MAX_WHY_WORDS = 10                      # aligned with the prompt ("<=10 words")
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WS = re.compile(r"\s+")


# ---- typed errors (error-handling) -----------------------------------------
class DistillError(Exception):
    code = "DISTILL_ERROR"

    def __init__(self, message: str):
        super().__init__(message)


class ConfigError(DistillError):
    code = "CONFIG_ERROR"


class TeacherError(DistillError):
    code = "TEACHER_ERROR"


class RateLimitError(DistillError):
    code = "RATE_LIMITED"

    def __init__(self, retry_after_s: float):
        super().__init__(f"rate limited; retry after {retry_after_s:.1f}s")
        self.retry_after_s = retry_after_s


# ---- untrusted-input handling (security-review) ----------------------------
def sanitize(text: str) -> str:
    """Strip control chars and collapse whitespace from untrusted teacher text."""
    if not isinstance(text, str):
        return ""
    return _WS.sub(" ", _CTRL.sub("", text)).strip()


def norm(s: str) -> str:
    return sanitize(s).lower()


def extract_json_array(text: str):
    """Pull a JSON array out of possibly fenced/prose-wrapped teacher output. Returns None on failure."""
    if not isinstance(text, str):
        return None
    t = text.strip()
    t = re.sub(r"^```(?:json)?|```$", "", t, flags=re.M).strip()
    i, j = t.find("["), t.rfind("]")
    if i == -1 or j == -1 or j < i:
        return None
    try:
        arr = json.loads(t[i:j + 1])
    except (ValueError, TypeError):
        return None
    return arr if isinstance(arr, list) else None


# ---- validation (security-review: whitelist, bounds) -----------------------
def valid_call(call) -> bool:
    """Structural validation for tool-call targets: {"calls":[{"t":...,"a":{...}}]}"""
    if not isinstance(call, dict):
        return False
    calls = call.get("calls")
    if not isinstance(calls, list) or not (1 <= len(calls) <= 3):
        return False
    for c in calls:
        if not isinstance(c, dict):
            return False
        t = c.get("t")
        a = c.get("a", {})
        if not isinstance(t, str) or not t.strip():
            return False
        if not isinstance(a, dict):
            return False
        for k, v in a.items():
            if not isinstance(k, str):
                return False
            if not isinstance(v, (str, int, float, bool)):
                return False
            if isinstance(v, str) and len(v) > 80:
                return False
    return True


def valid_example(ex, labels, seen, min_len=MIN_RULE_LEN, max_len=MAX_RULE_LEN, target_field=None) -> bool:
    """Shape + quality gate. Accepts only well-formed, in-whitelist, non-duplicate examples."""
    if not isinstance(ex, dict):
        return False
    rule = ex.get("rule")
    label = str(ex.get("label", "")).lower().strip()
    why = ex.get("why")
    if not isinstance(rule, str):
        return False
    rule = sanitize(rule)
    if not (min_len <= len(rule) <= max_len):
        return False
    if label not in labels:
        return False
    if not isinstance(why, str):
        return False
    why = sanitize(why)
    if not (MIN_WHY_WORDS <= len(why.split()) <= MAX_WHY_WORDS):
        return False
    if target_field == "call" and not valid_call(ex.get("call")):
        return False
    if norm(rule) in seen:
        return False
    seen.add(norm(rule))
    return True


def cleanup(ex: dict) -> dict:
    out = {"rule": sanitize(ex["rule"]), "label": str(ex["label"]).lower().strip(), "why": sanitize(ex["why"])}
    if isinstance(ex.get("call"), dict):
        out["call"] = ex["call"]
    return out


def to_minimind(ex: dict, label_prompt: str) -> dict:
    """MiniMind SFT row. Assistant target = compact JSON the model must learn to emit."""
    if isinstance(ex.get("call"), dict):
        answer = json.dumps({"calls": ex["call"]["calls"]}, ensure_ascii=False, separators=(",", ":"))
    else:
        answer = json.dumps({"label": ex["label"], "why": ex["why"]}, ensure_ascii=False)
    return {"conversations": [
        {"role": "user", "content": label_prompt.replace("{rule}", ex["rule"])},
        {"role": "assistant", "content": answer},
    ]}


# ---- teacher call with retry/backoff (error-handling) ----------------------
def _post_json(url: str, payload: dict, headers: dict, timeout: int) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def groq_chat(model: str, system: str, user: str, temperature: float) -> str:
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise ConfigError("GROQ_API_KEY not set in environment")
    payload = {"model": model,
               "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
               "temperature": temperature, "max_tokens": MAX_TOKENS}
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": USER_AGENT}
    last: DistillError | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return _post_json(GROQ_URL, payload, headers, REQUEST_TIMEOUT_S)["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:
            snippet = e.read()[:200].decode("utf-8", "replace")
            if e.code == 429:
                ra = float(e.headers.get("Retry-After") or 0) or min(BASE_BACKOFF_S * 2 ** (attempt - 1), MAX_BACKOFF_S)
                last = RateLimitError(ra)
            elif 500 <= e.code < 600:
                last = TeacherError(f"HTTP {e.code}: {snippet}")
            else:
                raise TeacherError(f"HTTP {e.code}: {snippet}")   # 4xx (except 429) => do not retry
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last = TeacherError(f"network: {e}")
        if attempt < MAX_RETRIES:
            delay = last.retry_after_s if isinstance(last, RateLimitError) else min(BASE_BACKOFF_S * 2 ** (attempt - 1), MAX_BACKOFF_S)
            print(f"  retry {attempt}/{MAX_RETRIES} in {delay:.1f}s ({last.code})", file=sys.stderr)
            time.sleep(delay)
    raise last  # type: ignore[misc]


def build(config_path: str, out_dir: str, target: int | None) -> dict:
    cfg = json.load(open(config_path))
    labels = [str(l).lower() for l in cfg["labels"]]
    target = target or cfg["target_examples"]
    out = pathlib.Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    models = [cfg["teacher_model"], *cfg.get("teacher_fallbacks", [])]
    default_label_prompt = ("Classify this Kalshi market resolution rule as one of " + "|".join(labels)
                            + ".\nRULE: {rule}\nReply with ONLY compact JSON: {\"label\":\"<label>\",\"why\":\"<=10 words\"}.")
    label_prompt = (cfg.get("label_prompt") or default_label_prompt).replace("{labels}", "|".join(labels))

    seen: set[str] = set()
    kept: list[dict] = []
    from collections import Counter
    counts: Counter = Counter()
    quota = max(1, target // len(labels))          # per-class quota -> guaranteed balance
    raw_count = failures = batches = 0
    while any(counts[l] < quota for l in labels) and batches < cfg["max_batches"]:
        m = models[(batches) % len(models)]           # off-by-one fix: primary used first
        batches += 1
        n = min(cfg["batch_size"], target - len(kept) + 6)
        prompt = cfg["seed_prompt"].replace("{n}", str(n))
        try:
            txt = groq_chat(m, cfg["system"], prompt, cfg.get("temperature", 1.0))
        except DistillError as e:
            failures += 1
            print(f"  [batch {batches}] teacher error on {m}: {e.code}: {e}", file=sys.stderr)
            continue
        arr = extract_json_array(txt)
        if arr is None:
            failures += 1
            print(f"  [batch {batches}] unparseable output from {m}", file=sys.stderr)
            continue
        raw_count += len(arr)
        for e in arr:
            if valid_example(e, labels, seen, cfg.get("min_input_len", MIN_RULE_LEN), cfg.get("max_input_len", MAX_RULE_LEN), cfg.get("target_field")):
                lab = str(e["label"]).lower().strip()
                if counts[lab] >= quota:            # class already full -> reject (balance)
                    continue
                counts[lab] += 1
                kept.append(cleanup(e))
        print(f"  [batch {batches}] {m}: +{len(arr)} raw -> kept {len(kept)} {dict(counts)}")

    if not kept:
        raise DistillError("no valid examples produced — all batches failed or were rejected")

    random.seed(7); random.shuffle(kept)
    hold = min(cfg.get("eval_holdout", 0), max(0, len(kept) - 1))
    holdout, train = kept[:hold], kept[hold:]
    stem = cfg.get("name", "dataset")
    (out / f"sft_{stem}.jsonl").write_text("".join(json.dumps(to_minimind(x, label_prompt), ensure_ascii=False) + "\n" for x in train))
    (out / f"eval_{stem}.jsonl").write_text("".join(json.dumps(to_minimind(x, label_prompt), ensure_ascii=False) + "\n" for x in holdout))
    (out / f"raw_{stem}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in kept))

    from collections import Counter
    stats = {"raw_generated": raw_count, "kept": len(kept), "train": len(train), "holdout": len(holdout),
             "label_dist": dict(Counter(x["label"] for x in kept)), "batches": batches, "failures": failures}
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--out", default="data")
    ap.add_argument("--target", type=int, default=None)
    args = ap.parse_args()
    try:
        stats = build(args.config, args.out, args.target)
    except DistillError as e:
        print(f"ERROR [{e.code}]: {e}", file=sys.stderr)
        return 1
    print("== DONE ==", json.dumps(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
