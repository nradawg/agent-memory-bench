"""Run the memory benchmark with the offline MockLLM and print the tradeoff table.

    python examples/demo.py
"""

from memory_bench import run_bench
from memory_bench.report import render


def main() -> None:
    results = run_bench()
    print(render(results))


if __name__ == "__main__":
    main()
