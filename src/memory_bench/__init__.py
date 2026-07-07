"""agent-memory-bench: benchmarking agent memory strategies on a recall task.

The public surface is small: build (or take the default) :class:`Scenario`, run
:func:`run_bench`, and render the tradeoff with :func:`memory_bench.report.render`.
"""

from .bench import StrategyResult, run_bench, run_strategy
from .llm import MockLLM, format_prompt, get_llm
from .retriever import Retriever, overlap_score
from .scenario import Fact, Probe, Scenario, Turn, default_scenario
from .strategies import (
    FullContext,
    MemoryStrategy,
    NoMemory,
    Retrieval,
    Tiered,
    compress,
    default_strategies,
)
from .tokens import count_tokens, token_set, tokenize

__version__ = "0.1.0"

__all__ = [
    "StrategyResult",
    "run_bench",
    "run_strategy",
    "MockLLM",
    "format_prompt",
    "get_llm",
    "Retriever",
    "overlap_score",
    "Fact",
    "Probe",
    "Scenario",
    "Turn",
    "default_scenario",
    "FullContext",
    "MemoryStrategy",
    "NoMemory",
    "Retrieval",
    "Tiered",
    "compress",
    "default_strategies",
    "count_tokens",
    "token_set",
    "tokenize",
]
