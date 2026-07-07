"""The four memory strategies, behind one interface.

Every strategy sees the same stream of observed facts via :meth:`observe` and, at
probe time, returns the context it would feed the model via :meth:`context_for`.
The strategies differ only in *what they choose to keep and surface* — which is
exactly the axis the benchmark measures against token cost.
"""

from __future__ import annotations

from .retriever import Retriever
from .tokens import tokenize

# Function words carry little retrieval signal, so the running summary drops them
# to compress each fact down to its content-bearing tokens (which include the
# distinctive answer, e.g. ``vault-7``).
_STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "on", "in", "at",
        "of", "to", "for", "by", "and", "or", "so", "that", "it", "you", "do", "does",
        "did", "how", "what", "when", "where", "which", "who", "why", "will", "would",
        "should", "can", "next", "every", "has", "have", "with", "as", "this", "here",
        "there", "please", "make", "sure", "know", "note", "them", "they", "we",
    }
)


def compress(fact: str) -> str:
    """Compress a fact to its content tokens for the running summary."""
    return " ".join(tok for tok in tokenize(fact) if tok not in _STOPWORDS)


class MemoryStrategy:
    """Common interface: observe facts as they arrive, supply context per query."""

    name = "base"

    def observe(self, fact: str) -> None:
        raise NotImplementedError

    def context_for(self, query: str) -> list[str]:
        raise NotImplementedError


class NoMemory(MemoryStrategy):
    """Remembers nothing. The zero-cost, zero-recall floor."""

    name = "NoMemory"

    def observe(self, fact: str) -> None:
        return None

    def context_for(self, query: str) -> list[str]:
        return []


class FullContext(MemoryStrategy):
    """Stuffs every observed fact into context. Highest recall, highest token cost."""

    name = "FullContext"

    def __init__(self) -> None:
        self._facts: list[str] = []

    def observe(self, fact: str) -> None:
        self._facts.append(fact)

    def context_for(self, query: str) -> list[str]:
        return list(self._facts)


class Retrieval(MemoryStrategy):
    """Lexical top-k retrieval. Low token cost, but misses whatever it fails to rank."""

    name = "Retrieval"

    def __init__(self, k: int = 2) -> None:
        self.k = k
        self._store = Retriever()

    def observe(self, fact: str) -> None:
        self._store.add(fact)

    def context_for(self, query: str) -> list[str]:
        return self._store.top_k(query, self.k)


class Tiered(MemoryStrategy):
    """A compressed running summary of *all* facts plus top-k retrieval of full facts.

    The summary is the safety net that pure retrieval lacks: even when the
    retriever buries an older fact, its compressed form is still in context, so
    recall stays high — at a fraction of full-context tokens because function
    words (and long, generic filler) shrink away.
    """

    name = "Tiered"

    def __init__(self, k: int = 2) -> None:
        self.k = k
        self._store = Retriever()
        self._summary: list[str] = []

    def observe(self, fact: str) -> None:
        self._store.add(fact)
        summarized = compress(fact)
        if summarized:
            self._summary.append(summarized)

    def context_for(self, query: str) -> list[str]:
        retrieved = self._store.top_k(query, self.k)
        summary_set = set(self._summary)
        # Summary first (compressed long-term memory), then any retrieved full
        # facts that add detail beyond what the summary already holds.
        extra = [r for r in retrieved if r not in summary_set]
        return list(self._summary) + extra


def default_strategies() -> list[MemoryStrategy]:
    """A fresh instance of each strategy, in tradeoff-narrative order."""
    return [NoMemory(), Retrieval(), Tiered(), FullContext()]
