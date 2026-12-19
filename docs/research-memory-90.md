# Research addendum — can we actually cut AI API usage 90%?

*Companion to `blueprint-memory.md`. Numbers below are quoted from paper abstracts indexed
via OpenAlex; identifiers were resolved against OpenAlex, not recalled.*

## Verdict

**90% is defensible — for repetitive, narrow workloads (routing, tagging, extraction,
classification).** That is exactly the shape of the work GPUless targets. It is **not**
defensible for open-ended generation, and the binding constraint is the *repetition rate of
the workload*, not the cleverness of the technique.

The stack that gets there, in order: **cache → local small model → API for the residue.**

## The evidence

| # | Finding | Effect size | Source |
|---|---|---|---|
| 1 | Semantic cache on real query categories | **61.6–68.8% cache hit rate → up to 68.8% fewer API calls**, positive-hit accuracy **>97%** | GPT Semantic Cache, 2024 · `10.48550/arxiv.2411.05276` |
| 2 | Semantic cache, serving speed | **2–10× faster on a hit** | GPTCache, NLPOSS 2023 · `10.18653/v1/2023.nlposs-1.24` |
| 3 | User-local cache, hit/miss decision quality | **+17% F-score, +20% precision** on hit-vs-miss; **−83% storage** | MeanCache, IPDPS 2025 · `10.1109/ipdps64566.2025.00117` |
| 4 | LLM cascade | **up to 98% cost reduction** at GPT-4-level accuracy; or +4% accuracy at equal cost | FrugalGPT, 2024 · `10.48550/arxiv.2305.05176` |
| 5 | Learned routing between models | **85% cost reduction** class of result | RouteLLM, 2025 · `10.48550/arxiv.2406.18665` |
| 6 | Per-step routing in agentic workflows | enterprise agents **waste 60–80% of inference budget** on subtasks small models handle equally well; **72% cost cut while retaining 97.3% of frontier quality** | AgentRouter, 2026 |
| 7 | Token/prompt optimization at enterprise scale | **−90.2% billed input tokens, −89.5% blended cost** | Token-Optimized Prompt Engineering, 2026 |
| 8 | Retrieval from past examples beats pure parametric memory | foundational result, 1410 citations | kNN-LM, 2020 · `10.48550/arxiv.1911.00172` |
| 9 | Skill libraries: store past successes, retrieve by situation | foundational agent result, 5003 citations | Voyager, 2024 · `10.48550/arxiv.2305.16291` |
| 10 | Fine-tuning vs in-context learning on narrow tasks | ICL **saturates at 25–50 examples**; **~50 labeled samples** suffice for LoRA to overtake every ICL strategy | When Does Fine-Tuning Overtake Prompting?, 2026 |

## What this changes in our design

**1. Ordering is now evidence-backed.** Cache first (cheapest possible exit), then the 64M
local model, then the API only for what neither can do. Findings 1, 4 and 5 are three
independent confirmations that this ordering is where the savings live.

**2. Finding 6 is the strongest external validation of the whole thesis.** Someone measured
it: enterprise agents burn **60–80%** of their inference budget on subtasks a small model
handles just as well. That is the market thesis, in a paper.

**3. Our data budget is already past the crossover.** Finding 10 says ~50 labeled samples is
where LoRA overtakes in-context learning on narrow tasks. Our forge run trained on **314
clean rows** and scored 85.7% on a held-out split. We are not under-trained; if anything we
can cut sample counts for a faster first-run experience.

**4. Our replay threshold (0.92 + prior success) is conservative and right.** Finding 1 gets
>97% correctness at cache level with tuned thresholds. Requiring prior success *on top* is
strictly safer than the published configuration.

**5. Multi-step agent work will NOT reach 90% with single-turn signals.** Finding 6 measured
RouteLLM at **31%** and FrugalGPT at **44%** when applied per-step, versus 72% for a
trajectory-aware router. If GPUless ever routes multi-step workflows, the routing signal must
consider the whole trajectory, not one message. This is a real architectural fork, logged
here so it isn't discovered the hard way.

## Where the 90% claim breaks

- **Novel queries.** The tail is, by definition, what never repeats. No cache helps.
- **Multi-step quality dependencies** (finding 6): per-step decisions miss trajectory-level
  quality.
- **Generation-shaped work.** Every finding above concerns *classification or selection*.
  None of them transfer to "write me a poem."
- **Stale entries.** Cached answers outliving the facts behind them.

## Confidence and caveats

- Effect sizes are quoted from **abstracts**, not from full-paper reproductions.
- Venue quality varies: GPTCache (NLPOSS) and MeanCache (IPDPS) are **peer-reviewed**;
  FrugalGPT, RouteLLM and GPT Semantic Cache are **arXiv preprints**. Findings 6, 7 and 10
  are recent preprints. Treat 1, 4, 5 as directional, 2, 3, 8, 9 as solid.
- Vendor performance claims were excluded from this sweep.
- **None of it has been reproduced on our hardware.** Which leads to the real next step.

## The only measurement that matters

Every number above is someone else's workload. The recorder from the blueprint answers it for
ours in a week: log every request, count how many are near-duplicates of a prior one at
≥0.92, and that percentage **is** the achievable API reduction on this machine.

If measured repetition is ≥70% and the local model covers most of the rest, 90% follows. If
measured repetition is 20%, no architecture saves us — and we learn that in a week instead of
in six months.
