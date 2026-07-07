"""LLM provider abstraction.

Offline-first: by default this uses :class:`MockLLM`, a deterministic, network-free
provider so tests and CI are reproducible and green without any API key. Set
``LLM_PROVIDER=anthropic`` (plus ``ANTHROPIC_API_KEY``) to route calls to real Claude.

The mock answers a probe by picking, from the *context the strategy supplied*, the
single item most lexically relevant to the query (or "I don't know." when nothing
overlaps). Crucially it ranks by length-normalized overlap (Jaccard), a stricter
notion of relevance than the raw-overlap retriever. So a fact the retriever failed
to surface is simply unavailable to the model — which cleanly isolates the effect of
the memory strategy: recall depends entirely on what the strategy put in context.
"""

from __future__ import annotations

import hashlib
import os
from typing import Protocol

from .tokens import token_set

DEFAULT_ANTHROPIC_MODEL = "claude-opus-4-8"

_DONT_KNOW = "I don't know."


class LLM(Protocol):
    """Minimal completion interface every provider implements."""

    def complete(self, prompt: str, **kwargs) -> str:  # pragma: no cover - protocol
        ...


def format_prompt(query: str, context: list[str]) -> str:
    """Render a query + supplied context facts into a single prompt string."""
    if context:
        body = "\n".join(f"- {c}" for c in context)
    else:
        body = "(none)"
    return f"QUERY: {query}\nCONTEXT:\n{body}"


class MockLLM:
    """Deterministic, offline model stand-in. Choices are a pure function of the prompt."""

    def complete(self, prompt: str, **kwargs) -> str:
        query, context = _parse_prompt(prompt)
        if query is None:
            # Not a memory-probe prompt: return a stable, hash-keyed canned answer.
            digest = hashlib.sha256(prompt.encode()).hexdigest()[:8]
            return f"[mock-response {digest}]"
        return self.answer(query, context)

    @staticmethod
    def answer(query: str, context: list[str]) -> str:
        """Pick the context item most relevant to ``query`` (Jaccard overlap).

        Returns "I don't know." when there is no context or nothing overlaps.
        Ties are resolved toward the first item, so the result is deterministic.
        """
        q = token_set(query)
        best: str | None = None
        best_score = 0.0
        for item in context:
            it = token_set(item)
            union = q | it
            score = len(q & it) / len(union) if union else 0.0
            if score > best_score:
                best_score = score
                best = item
        if best is None or best_score == 0.0:
            return _DONT_KNOW
        return best


class AnthropicLLM:
    """Real Claude provider. The SDK is imported lazily so it stays optional."""

    def __init__(self, model: str | None = None, api_key: str | None = None) -> None:
        self.model = model or os.environ.get("ANTHROPIC_MODEL", DEFAULT_ANTHROPIC_MODEL)
        self._api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self._api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is required for the anthropic provider.")

    def complete(self, prompt: str, **kwargs) -> str:
        import anthropic  # lazy: only needed when actually calling a real model

        client = anthropic.Anthropic(api_key=self._api_key)
        msg = client.messages.create(
            model=self.model,
            max_tokens=kwargs.get("max_tokens", 512),
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in msg.content if block.type == "text")


def get_llm(provider: str | None = None) -> LLM:
    """Return the configured provider. Defaults to the offline MockLLM."""
    provider = provider or os.environ.get("LLM_PROVIDER", "mock")
    if provider == "anthropic":
        return AnthropicLLM()
    if provider == "mock":
        return MockLLM()
    raise ValueError(f"Unknown LLM provider: {provider!r}")


def _parse_prompt(prompt: str) -> tuple[str | None, list[str]]:
    """Split a ``format_prompt`` string back into (query, context items)."""
    if "QUERY:" not in prompt:
        return None, []
    after_query = prompt.split("QUERY:", 1)[1]
    if "CONTEXT:" in after_query:
        query_part, context_part = after_query.split("CONTEXT:", 1)
    else:
        query_part, context_part = after_query, ""
    query = query_part.strip()
    context = [
        line.strip()[2:].strip()
        for line in context_part.splitlines()
        if line.strip().startswith("- ")
    ]
    return query, context
