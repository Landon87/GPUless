# GPUless Memory — blueprint

*Status: design. Nothing here is built yet. Everything it depends on already ships.*

## One line

**The model is cold start; the log is warm state.** Every action you take should make the
next one cheaper — and none of it should leave the machine.

## What this is (and isn't)

It is **memoization of intent**: `message → action`, remembered and replayed.

- Not a chatbot with a memory of your conversations.
- Not a bigger model. The model gets *less* work over time, not more.
- The model still ships, and still runs — on the long tail. That's the point.

The design goal is not "no AI." It is **shrinking the model's share of traffic** while
holding accuracy. A system where the model fires 10% of the time is a total win.

## Architecture

```
                 ┌─────────────────────────────────────────────┐
  user message → │  1. DISPATCHER                              │
                 │                                             │
                 │  embed (bge-small, 33M, MIT)                │
                 │      ↓                                      │
                 │  kNN over index  ── sim ≥ 0.92 ──┐          │
                 │      │                           │          │
                 │      │ miss                      │ hit      │
                 │      ↓                           ↓          │
                 │  [ MODEL 64M ]              [ REPLAY ]      │
                 └──────┬───────────────────────────┬──────────┘
                        │                           │
                        └──────────┬────────────────┘
                                   ↓
                        ┌──────────────────────┐
                        │ 2. RECORDER          │  every decision,
                        │  (append-only jsonl) │  every outcome
                        └──────────┬───────────┘
                                   ↓
                        ┌──────────────────────┐
                        │ 3. INDEX REBUILD     │  nightly, ~seconds
                        └──────────┬───────────┘
                                   ↓
                        ┌──────────────────────┐
                        │ 4. CONSOLIDATOR      │  fold repeated wins
                        │  (LoRA via forge)    │  into the model itself
                        └──────────────────────┘
```

Four parts. Three of them already exist in this repo.

| Part | State |
|---|---|
| Dispatcher (embed + kNN + threshold + model fallback) | **exists** — `bin/bouncer.py::route_hybrid`, `bin/router_retrieval.py` |
| Retrainer (fold data into the model) | **exists** — `gpuless forge` |
| Recorder | **missing** |
| Consolidator (decide what to fold, and when) | **missing** |

## Data model

One JSONL file, append-only, `~/.gpuless/memory/log.jsonl`:

```json
{"ts":1797683120,"msg":"remind me to call mom at 6","suggested":[{"t":"set_reminder","a":{"what":"call mom","when":"6pm"}}],"taken":[{"t":"set_reminder","a":{"what":"call mom","when":"6pm"}}],"outcome":"accepted","source":"model","sim":0.71,"ms":640}
```

Field notes — the two that matter most:

- **`taken`** — what actually ran, not what was suggested. Without this the log is worthless;
  it's the difference between remembering your behavior and remembering the model's guesses.
- **`outcome`** — `accepted | edited | rejected | unknown`. This is the label. It's also the
  thing no cloud provider can ever see.

`unknown` is honest and fine: most actions never report back. Treat `unknown` as weak
positive, `rejected` as a hard negative, `edited` as a near-miss worth learning from.

## Policy (defaults, all configurable)

- **Replay threshold 0.92** — deliberately above the 0.90 used for *suggestions*. Replaying
  is riskier than suggesting, so it earns a higher bar.
- **Require prior success.** A match replays only if that same call succeeded before. One
  lucky match is not a precedent.
- **Never auto-replay destructive actions** — send, post, delete, pay, purchase, trade,
  anything irreversible. These always surface for confirmation, regardless of confidence.
  Keep the class list in config so it's auditable.
- **Decay.** Examples older than `retention_days` (default 180) stop being eligible for
  replay, then get pruned. Behavior drifts; a log that never forgets gets confidently wrong.
- **Index cap** with value-based pruning (hit count × recency), so rebuilds stay in seconds.

## Safety

- Both conditions required to replay: **high similarity AND prior success**. Neither alone.
- Every replay is logged with `source: "replay"` so it can be audited and reverted.
- **Kill switch**: `GPULESS_MEMORY_OFF=1` disables replay instantly, logging continues.
- A replay that gets edited is auto-demoted: that example loses replay eligibility until it
  succeeds again.

## Privacy

This log is the most sensitive artifact on the machine — more than passwords, because it's
context. Design accordingly:

- **Local only. No telemetry. No account. No sync.** Not a setting — the default and the
  only supported mode.
- Encrypted at rest (whole-disk or `age`), file mode `0600`.
- **Scrub before write**: strip anything matching credentials, card numbers, and tokens.
  Never let a password end up in the log because someone typed it into a message.
- Retention enforced by a command that actually runs, not a promise:
  `gpuless memory prune --older-than 180d`
- **One command to wipe**: `gpuless memory forget --all` — deletes log, index, and embeddings.

## Install

Mirrors the rest of GPUless: one command, works offline, no service to sign up for.

```bash
pip install "gpuless[memory]"     # adds numpy + the embedder (already a dep of [route])
gpuless memory init               # creates ~/.gpuless/memory, writes defaults, prints paths
gpuless memory status             # what's logged, index size, last rebuild
```

Then use the router normally — **logging is on by default** once initialized, because a
memory you have to remember to turn on never gets turned on:

```bash
gpuless route --remember "remind me to call mom at 6"
```

Maintenance, all optional:

```bash
gpuless memory build              # rebuild the index (fast; also runs nightly via cron/automation)
gpuless memory stats              # hit rate, model share, latency saved, top replays
gpuless memory explain "<msg>"    # what WOULD happen: replay / model, and why
gpuless memory forget --all       # wipe everything
```

For agents, over MCP — read-only, so an agent can reason about the system but never
silently rewrite your memory:

| Tool | Purpose |
|---|---|
| `gpuless_memory_stats` | hit rate, model share, index size |
| `gpuless_memory_explain` | would this message replay or hit the model, and why |

**No write tools.** Deleting or editing memory is a human action, from a terminal.

## Metrics that prove it works

Track these from day one — if they don't move, the design is wrong:

| Metric | Expected direction |
|---|---|
| model share | **down** over weeks |
| replay hit rate | up, then plateaus (that plateau is the tail — it's real) |
| p50 latency: replay vs model | replay should be ~10× faster |
| edit rate on replays | must stay near zero; rising = threshold too low |

## Failure modes, named

1. **Stale memory.** You stop doing something, the log still replays it. → decay + prune.
2. **Silent wrong replay.** The dangerous one. → prior-success requirement + destructive
   class never auto-replays + edit-demotion.
3. **Index poisoning.** One bad accept becomes a precedent. → require N≥2 successes for
   auto-replay; keep `unknown` as weak, never as strong.
4. **Privacy breach.** → local-only, encrypted, one-command wipe.

## Build order (a weekend, honestly)

**Day 1** — Recorder. Log schema, `--remember` on route, `memory init/status/forget`.
Ship this alone and it's already useful: an auditable record of every routing decision.

**Day 2** — Index + dispatcher. Build the index from the log, wire the threshold and
prior-success rules, add the kill switch and `memory explain`. Run the existing eval to prove
no accuracy regression.

**Day 3** — Consolidator + metrics. Nightly job that folds repeated successes into the model
via `forge`, plus `memory stats`. Write the failure-mode tests first — this is the part that
can silently break.

## Legal posture

- Your own log, your own machine: no permission needed from anyone.
- **Other people's data changes everything.** Callers, customers, message contents → consent,
  retention, disclosure. In Florida, recording oral communications is **all-party consent**
  (Fla. Stat. § 934.03).
- **Automating third-party platforms** is governed by their ToS — contract terms, enforced by
  account bans. The existing human-paced, approval-gated design is the right posture; memory
  makes the automation better at the thing the ToS already limits.
- MiniMind's base is Apache-2.0, but some upstream training-data components are CC-BY-NC.
  Review before commercializing anything trained on that lineage.

## Why this can only be built here

A cloud vendor shipping this would be building a feature that makes its own revenue
disappear — every successful replay is a token they don't bill. They will ship prompt
caching (it cuts *their* costs) and stop there.

A local product has the opposite incentive: every replay is pure margin for the user.

That asymmetry is the whole business.
