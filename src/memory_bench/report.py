"""Plain-text rendering of the memory-strategy tradeoff table."""

from __future__ import annotations

from .bench import StrategyResult


def _table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    line = "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    sep = "  ".join("-" * widths[i] for i in range(len(headers)))
    body = "\n".join("  ".join(c.ljust(widths[i]) for i, c in enumerate(row)) for row in rows)
    return f"{line}\n{sep}\n{body}"


def render(results: list[StrategyResult]) -> str:
    """Render the recall-vs-tokens tradeoff table plus a one-line takeaway."""
    n_probes = results[0].total if results else 0
    rows = [
        [
            r.name,
            f"{r.recall:.0%}",
            f"{r.correct}/{r.total}",
            f"{r.total_tokens:,}",
            f"{r.avg_tokens:.1f}",
        ]
        for r in results
    ]
    header = f"=== Memory strategy tradeoff (mock LLM, {n_probes}-probe recall task) ==="
    table = _table(
        ["strategy", "recall", "correct", "tokens_fed", "tokens/probe"], rows
    )
    return f"{header}\n{table}\n\n{_takeaway(results)}"


def _takeaway(results: list[StrategyResult]) -> str:
    by_name = {r.name: r for r in results}
    full = by_name.get("FullContext")
    retr = by_name.get("Retrieval")
    tiered = by_name.get("Tiered")
    if not (full and retr and tiered) or full.total_tokens == 0:
        return "Recall rises with the tokens a strategy is willing to spend."
    saving = 1 - retr.total_tokens / full.total_tokens
    tiered_saving = 1 - tiered.total_tokens / full.total_tokens
    return (
        f"Retrieval recovers {retr.recall:.0%} recall for {saving:.0%} fewer tokens than "
        f"FullContext; Tiered matches {tiered.recall:.0%} recall at {tiered_saving:.0%} "
        "fewer tokens by keeping a compressed summary of everything."
    )
