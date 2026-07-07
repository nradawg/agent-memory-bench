"""Run every strategy over the scenario and measure the recall/cost tradeoff.

For each probe we record two things:

* **recall-correct** — did the model's answer contain the probe's gold answer
  token? Because the mock model can only answer from the context the strategy
  supplied, this measures whether the strategy surfaced the right memory.
* **tokens fed** — the number of tokens in the context the strategy put in front
  of the model for that probe.

Aggregated across probes these become recall-accuracy and total token cost per
strategy: the two axes of the tradeoff.
"""

from __future__ import annotations

from dataclasses import dataclass

from .llm import LLM, format_prompt, get_llm
from .scenario import Scenario, default_scenario
from .strategies import MemoryStrategy, default_strategies
from .tokens import count_tokens


@dataclass
class StrategyResult:
    name: str
    correct: int
    total: int
    total_tokens: int

    @property
    def recall(self) -> float:
        return self.correct / self.total if self.total else 0.0

    @property
    def avg_tokens(self) -> float:
        return self.total_tokens / self.total if self.total else 0.0


def run_strategy(strategy: MemoryStrategy, scenario: Scenario, llm: LLM) -> StrategyResult:
    """Replay the scenario for one strategy and score it."""
    correct = 0
    total = 0
    total_tokens = 0
    for turn in scenario.turns:
        if turn.kind == "tell" and turn.fact is not None:
            strategy.observe(turn.fact.text)
        elif turn.kind == "ask" and turn.probe is not None:
            context = strategy.context_for(turn.probe.query)
            total_tokens += sum(count_tokens(c) for c in context)
            answer = llm.complete(format_prompt(turn.probe.query, context))
            total += 1
            if turn.probe.answer.lower() in answer.lower():
                correct += 1
    return StrategyResult(
        name=strategy.name, correct=correct, total=total, total_tokens=total_tokens
    )


def run_bench(
    scenario: Scenario | None = None,
    llm: LLM | None = None,
    strategies: list[MemoryStrategy] | None = None,
) -> list[StrategyResult]:
    """Benchmark every strategy on the scenario. Defaults are fully offline."""
    scenario = scenario or default_scenario()
    llm = llm or get_llm()
    strategies = strategies or default_strategies()
    return [run_strategy(s, scenario, llm) for s in strategies]
