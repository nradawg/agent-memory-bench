# agent-memory-bench

![CI](https://github.com/nradawg/agent-memory-bench/actions/workflows/ci.yml/badge.svg)

**A tiny benchmark that puts agent memory strategies on the same recall task and shows the accuracy-vs-token-cost tradeoff between them.**

## Why this exists

Any agent that runs longer than a single turn hits the same wall: the conversation grows past what fits (or what you can afford) in the context window, and the agent starts forgetting things it was told. The 2026 toolkit for this — stuff everything in, retrieve top-k, keep a running summary — trades recall against tokens in ways that are easy to hand-wave about and hard to *see*. This repo makes the tradeoff concrete: it replays one multi-turn "you were told X, now recall X" task against four memory strategies and prints recall next to the tokens each one spent to get it.

## What it does

- **Four strategies, one interface.** `NoMemory`, `FullContext`, `Retrieval` (lexical top-k), and `Tiered` (compressed running summary + retrieval), all behind `observe(fact)` / `context_for(query)`.
- **A multi-turn recall scenario.** Early turns tell the agent ~12 facts interleaved with generic filler chatter; later turns quiz it on those facts. Each probe carries the gold fact and the exact answer a correct response must contain.
- **A clean isolation of the memory variable.** A deterministic `MockLLM` answers each probe *only* from the context the strategy supplied — so recall measures whether the strategy surfaced the right memory, not how smart the model is.
- **Deterministic, offline token accounting.** Every recall and token number is a pure function of the inputs — no embeddings, no network, no API key. Swap to real Claude with one env var.

## Quickstart

```bash
pip install -e .
python examples/demo.py
```

Output (produced entirely by the offline `MockLLM` on the bundled 12-probe scenario):

```
=== Memory strategy tradeoff (mock LLM, 12-probe recall task) ===
strategy     recall  correct  tokens_fed  tokens/probe
-----------  ------  -------  ----------  ------------
NoMemory     0%      0/12     0           0.0         
Retrieval    75%     9/12     428         35.7        
Tiered       100%    12/12    1,652       137.7       
FullContext  100%    12/12    2,328       194.0       

Retrieval recovers 75% recall for 82% fewer tokens than FullContext; Tiered matches 100% recall at 29% fewer tokens by keeping a compressed summary of everything.
```

Read it top to bottom and the tradeoff falls out: remembering nothing is free and useless; stuffing the whole transcript in is perfectly accurate and the most expensive; lexical retrieval buys back most of the recall for a fraction of the tokens; and a tiered summary-plus-retrieval design recovers the recall retrieval dropped while still costing well under full context.

## How it works / design decisions

- **The model can only answer from supplied context.** The `MockLLM` picks the context item most relevant to the query (length-normalized overlap) or says "I don't know." That makes recall a clean readout of the *memory strategy*: a fact the strategy never surfaced is simply gone.
- **The retriever and the model score relevance differently — on purpose.** The retriever ranks by raw token overlap (a cheap TF scorer that long, generic filler can game); the model judges by length-normalized overlap. So the retriever can bury a real fact under wordy chatter that the model itself would have ignored — which is exactly how a real lexical retriever fails, and why `Retrieval` here lands at 75% rather than 100%.
- **Tiered is the summary safety net.** It keeps a compressed, stop-word-stripped summary of *every* fact (which shrinks long filler away to almost nothing) plus top-k retrieval for detail. The summary rescues the older facts retrieval missed, so it matches full-context recall at a fraction of the tokens.
- **Deterministic by construction.** Word-level token counting and lexical scoring mean every number in the table is reproducible in CI with no key and no network.

## Using a real model

```bash
export LLM_PROVIDER=anthropic
export ANTHROPIC_API_KEY=sk-...          # never commit this; .env is gitignored
export ANTHROPIC_MODEL=claude-opus-4-8   # optional
python examples/demo.py
```

The `anthropic` SDK is an optional dependency, imported lazily only when this provider is selected. (With a real model, recall stops being a pure function of retrieval — the model can also reason around a partial context — which is itself an interesting thing to measure.)

## Results / metrics

For each strategy the bench reports recall accuracy, raw correct/total, total tokens fed to the model, and average tokens per probe. The numbers above are **mock output** on a deliberately small bundled scenario, chosen to make the ordering legible — they are an illustration of the tradeoff shape, not a claim about any real system's numbers. Point it at a larger fact set (or a real model) to get figures that mean something for your workload.

## Roadmap

- A larger, categorized fact set (facts that decay, facts that get updated/overwritten) so strategies are tested on staleness, not just recall.
- A recency-weighted retriever and an embedding-backed retriever behind the same interface, for an apples-to-apples lexical-vs-semantic comparison.
- Per-probe cost in dollars (token counts × a model price) alongside recall.
- A "context budget" mode: cap tokens per probe and measure recall under the cap.
- CSV/JSON export of per-probe results for plotting the Pareto frontier.

---
MIT © 2026 Nick Raddon
