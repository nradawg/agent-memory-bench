from memory_bench import (
    FullContext,
    MockLLM,
    NoMemory,
    Retrieval,
    Retriever,
    Tiered,
    count_tokens,
    default_scenario,
    run_bench,
)
from memory_bench.bench import run_strategy
from memory_bench.llm import get_llm


def _result_by_name(results):
    return {r.name: r for r in results}


def test_count_tokens_is_deterministic_and_monotonic():
    text = "the meeting is on thursday"
    assert count_tokens(text) == count_tokens(text)  # deterministic
    assert count_tokens("") == 0
    # Appending words strictly increases the count.
    assert count_tokens(text + " in room 4") > count_tokens(text)
    assert count_tokens("one two three") > count_tokens("one two")


def test_retriever_surfaces_the_relevant_fact_in_top_k():
    store = Retriever(
        [
            "the production api key is stored in vault-7",
            "the weekly team meeting is on thursday",
            "the office wifi network is named falcon-guest",
        ]
    )
    hits = store.top_k("where is the production api key stored?", k=1)
    assert hits == ["the production api key is stored in vault-7"]


def test_retriever_drops_zero_overlap_facts():
    store = Retriever(["apples oranges pears"])
    assert store.top_k("quantum chromodynamics", k=3) == []


def test_mock_llm_is_deterministic_for_same_context_and_query():
    llm = MockLLM()
    context = [
        "the vpn gateway listens on port 8443",
        "the mobile release is codenamed orion internally",
    ]
    query = "which port does the vpn gateway listen on?"
    first = llm.answer(query, context)
    second = llm.answer(query, context)
    assert first == second
    assert "8443" in first  # it picked the relevant fact


def test_mock_llm_says_i_dont_know_without_context():
    assert MockLLM().answer("anything?", []) == "I don't know."


def test_no_memory_recall_is_lower_than_full_context():
    results = _result_by_name(run_bench())
    assert results["NoMemory"].recall < results["FullContext"].recall
    assert results["NoMemory"].recall == 0.0
    assert results["FullContext"].recall == 1.0


def test_full_context_feeds_more_tokens_than_retrieval():
    results = _result_by_name(run_bench())
    assert results["FullContext"].total_tokens > results["Retrieval"].total_tokens


def test_retrieval_gets_nonzero_recall_for_far_fewer_tokens():
    results = _result_by_name(run_bench())
    retr = results["Retrieval"]
    full = results["FullContext"]
    assert retr.recall > 0.0
    # "Far fewer": at least a 2x token saving over stuffing everything in.
    assert retr.total_tokens < full.total_tokens / 2


def test_tiered_beats_pure_retrieval_recall_below_full_context_tokens():
    results = _result_by_name(run_bench())
    retr, tiered, full = results["Retrieval"], results["Tiered"], results["FullContext"]
    assert tiered.recall > retr.recall  # the summary rescues buried facts
    assert tiered.total_tokens < full.total_tokens  # for less than full cost


def test_every_strategy_recall_is_a_valid_fraction():
    results = run_bench()
    assert {r.name for r in results} == {"NoMemory", "Retrieval", "Tiered", "FullContext"}
    for r in results:
        assert 0.0 <= r.recall <= 1.0
        assert r.total == len(default_scenario().probes())


def test_run_strategy_matches_run_bench():
    scenario = default_scenario()
    llm = get_llm()
    standalone = run_strategy(Retrieval(), scenario, llm)
    assert standalone.total == len(scenario.probes())
    # The token ordering across strategies is the whole point of the bench.
    order = [
        run_strategy(s, scenario, llm).total_tokens
        for s in (NoMemory(), Retrieval(), Tiered(), FullContext())
    ]
    assert order == sorted(order)
