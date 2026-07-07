"""A lexical top-k retriever — no embeddings, no network.

Facts are scored against the query by counting how many distinct tokens they
share (a simple TF/overlap scorer). This deliberately mirrors a cheap production
retriever: it favours *lexical* matches and, because it counts every shared
token, it can be fooled by long, generic passages that happen to reuse common
words. That fallibility is the whole reason the benchmark exists — a retriever
that surfaces the wrong context makes the agent forget, no matter how good the
underlying model is.
"""

from __future__ import annotations

from .tokens import token_set


def overlap_score(query: str, fact: str) -> int:
    """Number of distinct tokens shared by ``query`` and ``fact``."""
    return len(token_set(query) & token_set(fact))


class Retriever:
    """An append-only store of fact strings with lexical top-k lookup."""

    def __init__(self, facts: list[str] | None = None) -> None:
        self._facts: list[str] = list(facts or [])

    def add(self, fact: str) -> None:
        self._facts.append(fact)

    def __len__(self) -> int:
        return len(self._facts)

    def top_k(self, query: str, k: int) -> list[str]:
        """Return up to ``k`` stored facts ranked by lexical overlap with ``query``.

        Facts with zero overlap are dropped. Ties are broken toward the more
        recently observed fact, matching how recency-biased memory stores behave.
        """
        q = token_set(query)
        scored = [
            (len(q & token_set(fact)), idx, fact) for idx, fact in enumerate(self._facts)
        ]
        # Highest score first; on a tie the larger index (more recent) wins.
        scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
        return [fact for score, _, fact in scored[:k] if score > 0]
