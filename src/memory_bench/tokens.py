"""Deterministic, offline token accounting.

Real token cost depends on the model's tokenizer, but for a benchmark that only
needs *relative* cost between memory strategies a stable word-level count is
enough — and it keeps the whole harness dependency-free and reproducible. Every
number in the report is a pure function of the input text.

``count_tokens`` is the metric the bench reports as "tokens fed to the model";
``token_set`` / ``tokenize`` back the lexical scoring in the retriever and the
mock model.
"""

from __future__ import annotations

import re

# A token is a run of word characters, keeping hyphenated identifiers such as
# ``vault-7`` or ``falcon-guest`` intact so a fact's distinctive answer survives.
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Split ``text`` into lowercased word tokens (order preserved)."""
    return _TOKEN_RE.findall(text.lower())


def count_tokens(text: str) -> int:
    """Return the number of tokens in ``text``.

    Deterministic and monotonic: appending more words never decreases the count.
    This is the unit the benchmark uses to measure the context a strategy feeds
    to the model.
    """
    return len(tokenize(text))


def token_set(text: str) -> set[str]:
    """Return the set of distinct tokens in ``text`` (used for lexical overlap)."""
    return set(tokenize(text))
