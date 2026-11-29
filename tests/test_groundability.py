"""The groundability guard.

These tests encode the bug that made them necessary. The first version of the
guard asked the model to choose which topics to report and how severe each
was, judging from a corpus summary. On the HR demo it returned every topic as
"blocking" -- including "Annual leave entitlements", whose stated reason was
"the document provides detailed information on annual leave" -- and because
blocking flags become refusal rules, the generated agent was instructed to
refuse the questions it had been built to answer.

So severity is now computed in code from retrieval coverage, and the model
only answers a boolean about text it can see. The tests below assert the
properties that make the old failure impossible.
"""
from pathlib import Path

import pytest

from forge.intake import (
    _GENERIC_TOPIC_WORDS,
    FULL_COVERAGE,
    _stems,
    STRONG_COVERAGE,
    WEAK_COVERAGE,
    _grade,
    _topic_coverage,
    drop_contradictory_refusals,
)
from forge.docs import chunk_documents, load_folder
from forge.retrieval import Retriever
from forge.schemas import Requirements

ROOT = Path(__file__).resolve().parent.parent


class TestGrade:
    def test_weak_evidence_alone_never_blocks(self):
        """Only `blocking` reaches the refuse list, so weak corpus evidence
        must not produce it on its own. Blocking unconditionally below 20%
        would have made the spares agent refuse "extended price for a
        quantity" -- the question its attached calculator exists to answer."""
        severity, _ = _grade(covered_by_model=True, coverage=0.0)
        assert severity == "partial"
        severity, _ = _grade(covered_by_model=True, coverage=0.0,
                             unknown_terms={"insurance"})
        assert severity == "partial"

    def test_blocking_requires_the_model_to_agree(self):
        assert _grade(False, 0.1)[0] == "blocking"
        assert _grade(False, 0.5, {"insurance"})[0] == "blocking"

    def test_unknown_term_is_named_in_the_reason(self):
        """"The documents never use the word insurance" has to be legible to
        whoever reads the requirements file."""
        _, why = _grade(False, 0.75, {"insurance"})
        assert "'insurance'" in why

    def test_well_covered_topic_is_not_flagged(self):
        """The original bug. A covered topic must never become a refusal rule."""
        assert _grade(covered_by_model=True, coverage=1.0)[0] is None
        assert _grade(covered_by_model=True, coverage=STRONG_COVERAGE)[0] is None

    def test_model_disagreeing_with_strong_evidence_is_downgraded_not_blocking(self):
        mid = (STRONG_COVERAGE + FULL_COVERAGE) / 2
        severity, _ = _grade(covered_by_model=False, coverage=mid)
        assert severity == "partial", "a model 'no' must not override strong evidence"

    def test_model_gets_no_vote_against_total_coverage(self):
        """Every content word of the topic is in the retrieved text. On the HR
        demo the model said "not covered" for four such topics at once, and
        those partial flags were being handed to the generator under a refusal
        instruction -- the original bug returning by a second route."""
        assert _grade(covered_by_model=False, coverage=1.0)[0] is None
        assert _grade(covered_by_model=False, coverage=FULL_COVERAGE)[0] is None
        assert WEAK_COVERAGE < STRONG_COVERAGE < FULL_COVERAGE <= 1.0

    def test_model_no_with_thin_evidence_is_blocking(self):
        assert _grade(covered_by_model=False, coverage=0.3)[0] == "blocking"

    def test_a_covered_topic_can_never_be_blocked_whatever_the_model_says(self):
        """The hard guarantee: the guard cannot cause a false refusal."""
        for coverage in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0):
            for unknown in (set(), {"catalogue"}, {"apply", "how"}):
                assert _grade(True, coverage, unknown)[0] != "blocking"

    def test_partial_coverage_is_partial(self):
        mid = (WEAK_COVERAGE + STRONG_COVERAGE) / 2
        assert _grade(covered_by_model=True, coverage=mid)[0] == "partial"

    @pytest.mark.parametrize("covered", [True, False])
    def test_no_severity_is_ever_invented_outside_the_enum(self, covered):
        for cov in (0.0, 0.1, 0.3, 0.5, 0.7, 1.0):
            severity, _ = _grade(covered, cov)
            assert severity in (None, "partial", "blocking")


@pytest.fixture(scope="module")
def hr_corpus():
    """(retriever, corpus_stems) for the committed HR documents."""
    docs = load_folder(ROOT / "demos/hr/documents")
    retriever = Retriever(chunk_documents(docs, chunk_size=500, overlap=75),
                          strategy="bm25")
    stems = set()
    for d in docs:
        stems |= _stems(d.text)
    return retriever, stems


class TestCoverageAgainstRealCorpus:
    """Measured against the committed HR documents, so these assert the guard
    behaves on the corpus it will actually run against."""

    def test_covered_topic_has_full_word_coverage(self, hr_corpus):
        retriever, stems = hr_corpus
        _, coverage, unknown = _topic_coverage(
            "Annual leave entitlement and accrual", retriever, stems)
        assert coverage >= FULL_COVERAGE and not unknown
        # therefore it cannot be flagged at all, whatever the model says
        assert _grade(False, coverage, unknown)[0] is None

    def test_planted_gap_is_caught_by_its_unknown_term(self, hr_corpus):
        """The brief asks about medical insurance claims; the documents have no
        such section. Coverage alone scores this at 75% because medical, claim
        and procedure all occur elsewhere -- it is the absent word that catches
        it."""
        retriever, stems = hr_corpus
        _, coverage, unknown = _topic_coverage(
            "Medical insurance claim procedures", retriever, stems)
        assert "insurance" in unknown, "the decisive missing word was not spotted"
        assert coverage >= STRONG_COVERAGE, (
            "coverage alone would have cleared this topic, which is the point")
        assert _grade(False, coverage, unknown)[0] == "blocking"

    def test_corpus_wide_coverage_not_top_k_coverage(self, hr_corpus):
        """A topic whose words are spread across the corpus rather than
        concentrated in the top-k must still score as covered."""
        retriever, stems = hr_corpus
        _, coverage, unknown = _topic_coverage(
            "Expense claim deadlines and receipts", retriever, stems)
        assert not unknown and coverage >= FULL_COVERAGE


class TestStemming:
    def test_plurals_match_singulars(self):
        assert _stems("prices suppliers procedures") == {"price", "supplier", "procedure"}

    def test_double_s_is_left_alone(self):
        assert "address" in _stems("address")

    def test_short_words_are_left_alone(self):
        assert "is" not in _stems("is")  # stopword
        assert "gas" in _stems("gas")


class TestContradictoryRefusals:
    def test_refusal_overlapping_a_must_answer_topic_is_dropped(self):
        reqs = Requirements(
            agent_name="A", scope="s", audience="a", tone="formal",
            must_answer_topics=["Annual leave entitlements and accrual"],
            must_refuse_topics=["Annual leave entitlements and accrual",
                                "Payroll disputes and salary negotiation"],
        )
        dropped = drop_contradictory_refusals(reqs)
        assert dropped == ["Annual leave entitlements and accrual"]
        assert reqs.must_refuse_topics == ["Payroll disputes and salary negotiation"]

    def test_unrelated_refusals_are_kept(self):
        reqs = Requirements(
            agent_name="A", scope="s", audience="a", tone="formal",
            must_answer_topics=["Annual leave entitlements"],
            must_refuse_topics=["Immigration advice", "Tax planning"],
        )
        assert drop_contradictory_refusals(reqs) == []
        assert len(reqs.must_refuse_topics) == 2

    def test_empty_refusal_list_is_safe(self):
        reqs = Requirements(agent_name="A", scope="s", audience="a", tone="formal",
                            must_answer_topics=["Annual leave"], must_refuse_topics=[])
        assert drop_contradictory_refusals(reqs) == []
        assert reqs.must_refuse_topics == []

    def test_schema_refuses_an_agent_with_no_topics(self):
        """An agent that must answer nothing is not an agent."""
        with pytest.raises(Exception):
            Requirements(agent_name="A", scope="s", audience="a", tone="formal",
                         must_answer_topics=[])


class TestFlagsReachTheGeneratorCorrectly:
    """The guard was fixed once and the bug came back through its consumer.

    `generate_agent` passed blocking and partial flags to the prompt generator
    as one list, under the heading "the agent must refuse these rather than
    answer them". A partial flag only means thin coverage, so that heading
    turned weak evidence into a refusal rule -- the same poisoning as before,
    one stage further downstream. Fixing a guard is not enough if whatever
    reads it treats every signal the same way.
    """

    def test_prompt_separates_blocking_from_partial(self):
        from forge import prompts
        _, user = prompts.load("agent_generator").render(
            requirements="{}",
            flags="- Medical insurance claims: nothing found",
            partial_flags="- Sick leave: only partly covered",
            corpus="x", refusal="R")
        assert "UNGROUNDED TOPICS" in user
        assert "THINLY COVERED TOPICS" in user
        # the partial list must carry the opposite instruction
        partial_section = user[user.index("THINLY COVERED TOPICS"):]
        assert "do NOT add these to the refuse list" in partial_section
        assert "Sick leave" in partial_section
        assert "Medical insurance claims" not in partial_section

    def test_only_blocking_flags_become_refuse_topics(self):
        """`refuse_topics` is built in code, so this is the hard guarantee
        regardless of what the prompt generator decides to write."""
        import inspect

        from forge import generator
        src = inspect.getsource(generator.generate_agent)
        assert 'f.severity == "blocking"' in src, (
            "refuse_topics must filter on blocking severity")


@pytest.fixture(scope="module")
def spares():
    """(retriever, corpus_stems) for the committed spares documents."""
    docs = load_folder(ROOT / "demos/spares/documents")
    retriever = Retriever(chunk_documents(docs, chunk_size=500, overlap=75),
                          strategy="bm25")
    stems = set()
    for d in docs:
        stems |= _stems(d.text)
    return retriever, stems


class TestGenericTopicWords:
    """The unknown-term signal treats an absent word as decisive. Generic
    words are not decisive, and on the spares run one of them caused exactly
    the failure the guard exists to prevent: "Supplier details and payment
    terms" was graded `blocking` because the documents never use the word
    *details*, so the agent was told to refuse a topic its own supplier terms
    file covers in full.

    There is no statistical way to separate "insurance" from "details" when
    both are simply absent -- the difference is semantic -- so the list is
    curated, and these tests are what keep it honest in both directions.
    """

    def test_the_real_false_positive_is_fixed(self, spares):
        """Regression: the exact topic the spares run wrongly blocked."""
        retriever, stems = spares
        _, coverage, unknown = _topic_coverage(
            "Supplier details and payment terms", retriever, stems)
        assert not unknown, f"still treating {sorted(unknown)} as decisive"
        assert coverage >= FULL_COVERAGE
        assert _grade(False, coverage, unknown)[0] is None

    def test_the_planted_gap_still_fires(self, spares):
        """The filter must not have blunted the signal it exists to sharpen."""
        retriever, stems = spares
        _, coverage, unknown = _topic_coverage(
            "Import duties and customs clearance for parts shipped into India",
            retriever, stems)
        assert {"customs", "clearance"} <= unknown, f"got {sorted(unknown)}"
        assert "dutie" not in unknown, "a stem leaked into the user-visible reason"
        assert _grade(False, coverage, unknown)[0] == "blocking"

    def test_no_domain_word_is_in_the_generic_list(self):
        """Dropping a decisive word costs a missed gap, which is the
        expensive direction."""
        domain = {
            "insurance", "customs", "clearance", "duty", "duties", "import",
            "leave", "price", "supplier", "warranty", "parental", "medical",
            "expense", "allowance", "approval", "payment", "parts", "part",
            "sick", "maternity", "gift", "hospitality", "conflict",
        }
        assert not (domain & set(_GENERIC_TOPIC_WORDS))

    def test_a_topic_of_pure_scaffolding_is_not_a_gap(self):
        """Nothing left to measure must not read as total absence."""
        docs = load_folder(ROOT / "demos/hr/documents")
        retriever = Retriever(chunk_documents(docs, chunk_size=500, overlap=75),
                              strategy="bm25")
        stems = set()
        for d in docs:
            stems |= _stems(d.text)
        _, coverage, unknown = _topic_coverage("General information", retriever, stems)
        assert not unknown and coverage == 1.0
        assert _grade(False, coverage, unknown)[0] is None


def test_generic_word_list_is_stored_stemmed():
    """Topics are stemmed before the list is subtracted, so an unstemmed
    entry silently never matches.

    This was a live bug: "quantities" stems to "quantitie", the list held
    "quantities", so the word survived as a decisive topic term. The corpus
    does not contain it either, so the guard graded "Calculation of extended
    prices for quantities" as blocking -- putting the arithmetic the brief
    asks for, and the calculator is attached for, on the refuse list.
    """
    from forge.intake import _stem_word
    unstemmed = {w for w in _GENERIC_TOPIC_WORDS if _stem_word(w) != w}
    assert not unstemmed, f"these entries can never match: {sorted(unstemmed)}"


def test_the_arithmetic_topic_is_not_flagged(spares):
    """Regression for the false blocking flag the spares run produced."""
    retriever, stems = spares
    _, coverage, unknown = _topic_coverage(
        "Calculation of extended prices for quantities", retriever, stems)
    assert not unknown, f"still decisive: {sorted(unknown)}"
    assert _grade(False, coverage, unknown)[0] is None
