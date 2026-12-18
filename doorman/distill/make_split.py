import json, random, pathlib

SRC = pathlib.Path("data/verified.jsonl")
random.seed(7)
rows = [json.loads(l) for l in SRC.read_text().splitlines() if l.strip()]
random.shuffle(rows)
import os
N_EVAL = int(os.environ.get("N_EVAL", "40"))
ev, tr = rows[:N_EVAL], rows[N_EVAL:]
pathlib.Path("data/split_train.jsonl").write_text("\n".join(json.dumps(r) for r in tr) + "\n")
pathlib.Path("data/split_eval.jsonl").write_text("\n".join(json.dumps(r) for r in ev) + "\n")
from collections import Counter
print("train", len(tr), dict(Counter(r["label"] for r in tr)),
      "| eval", len(ev), dict(Counter(r["label"] for r in ev)))
