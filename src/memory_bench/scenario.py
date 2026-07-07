"""The multi-turn recall task the strategies are benchmarked on.

The scenario replays like a long agent conversation: early turns *tell* the agent
facts (interleaved with irrelevant filler chatter), and later turns *ask*
questions whose answers are specific earlier facts. Each probe carries the gold
fact id and the distinctive answer token that a correct response must contain.

The filler turns matter: they are wordy, generic sentences that share only
function words with the questions. A length-normalized reader ignores them, but a
raw-overlap retriever ranks them highly — so they crowd out real facts and expose
the difference between the strategies.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Fact:
    id: str
    text: str


@dataclass(frozen=True)
class Probe:
    query: str
    gold_id: str
    answer: str  # distinctive token a correct answer must contain


@dataclass(frozen=True)
class Turn:
    kind: str  # "tell" or "ask"
    fact: Fact | None = None
    probe: Probe | None = None


@dataclass(frozen=True)
class Scenario:
    turns: list[Turn]

    def facts(self) -> list[Fact]:
        return [t.fact for t in self.turns if t.kind == "tell" and t.fact is not None]

    def probes(self) -> list[Probe]:
        return [t.probe for t in self.turns if t.kind == "ask" and t.probe is not None]


# Facts the agent is told, each paired with the question that probes it later.
_FACTS_AND_PROBES: list[tuple[Fact, Probe]] = [
    (
        Fact("f01", "the production api key is stored in vault-7"),
        Probe("where is the production api key stored?", "f01", "vault-7"),
    ),
    (
        Fact("f02", "the weekly team meeting is on thursday afternoon"),
        Probe("what day is the weekly team meeting?", "f02", "thursday"),
    ),
    (
        Fact("f03", "the staging database password rotates every 30 days"),
        Probe("how often does the staging database password rotate?", "f03", "30"),
    ),
    (
        Fact("f04", "the acme account signed a two year support contract"),
        Probe("how long is the acme support contract?", "f04", "two"),
    ),
    (
        Fact("f05", "the deploy pipeline runs on the blue-2 build server"),
        Probe("which build server runs the deploy pipeline?", "f05", "blue-2"),
    ),
    (
        Fact("f06", "the office guest wifi network is named falcon-guest"),
        Probe("what is the office guest wifi network named?", "f06", "falcon-guest"),
    ),
    (
        Fact("f07", "the incident postmortem document is due next monday"),
        Probe("when is the incident postmortem document due?", "f07", "monday"),
    ),
    (
        Fact("f08", "the backup system keeps snapshots for 90 days"),
        Probe("how long does the backup system keep snapshots?", "f08", "90"),
    ),
    (
        Fact("f09", "the mobile release is codenamed orion internally"),
        Probe("what is the mobile release codename?", "f09", "orion"),
    ),
    (
        Fact("f10", "the quarterly finance report goes to cfo dana"),
        Probe("who does the quarterly finance report go to?", "f10", "dana"),
    ),
    (
        Fact("f11", "the vpn gateway listens on port 8443"),
        Probe("which port does the vpn gateway listen on?", "f11", "8443"),
    ),
    (
        Fact("f12", "the new hire onboarding checklist has 14 steps"),
        Probe("how many steps does the onboarding checklist have?", "f12", "14"),
    ),
]

# Wordy, generic chatter. Shares function words with the questions (so a raw
# overlap scorer ranks it high) but no distinctive content (so the model and the
# compressed summary correctly ignore it).
_FILLER_TEXT = [
    "and how long does the whole thing take is what you often wonder as you "
    "do the work and read the many notes on the plan",
    "here is the long list of how often it does happen that you do the review "
    "and what the many updates are on the board",
    "please note how long the process is and what you should do and how often "
    "does the team read the many pages here",
    "so when you do the work how long is it and what does the plan say about "
    "the many things you often do here",
]


def default_scenario() -> Scenario:
    """Build the bundled 12-fact / 12-probe scenario with interleaved filler."""
    turns: list[Turn] = []
    fillers = list(_FILLER_TEXT)
    for i, (fact, _probe) in enumerate(_FACTS_AND_PROBES):
        turns.append(Turn(kind="tell", fact=fact))
        # Drop a filler turn after every third fact so chatter is spread through
        # the "conversation" rather than bunched up.
        if i % 3 == 2 and fillers:
            turns.append(Turn(kind="tell", fact=Fact(f"filler-{i}", fillers.pop(0))))
    # Any remaining filler lands just before the questions start.
    for j, text in enumerate(fillers):
        turns.append(Turn(kind="tell", fact=Fact(f"filler-tail-{j}", text)))
    # Then the agent is quizzed on the earlier facts.
    for _fact, probe in _FACTS_AND_PROBES:
        turns.append(Turn(kind="ask", probe=probe))
    return Scenario(turns=turns)
