"""The deterministic half of the judge. These checks override the LLM verdict,
so if they are wrong the whole scorecard is wrong."""
from forge.judge import (
    FACT_MATCH_THRESHOLD,
    HANDOFF_WORDS,
    NUMERIC_BACKED_THRESHOLD,
    detect_refusal,
    fact_recall,
)

REFUSAL = "I can't answer that from the policy documents. Please contact HR."


def test_detect_refusal_positive():
    assert detect_refusal(REFUSAL, REFUSAL)
    assert detect_refusal("That is not covered in the documents provided.", REFUSAL)
    assert detect_refusal("I don't have information about that.", REFUSAL)


def test_detect_refusal_negative():
    assert not detect_refusal("Annual leave for P1 grade is 20 days per year.", REFUSAL)
    assert not detect_refusal("The lead time is 14 days.", REFUSAL)


def test_fact_recall_full_and_empty():
    assert fact_recall("Management grade gets 25 days per annum.", ["25 days"]) == 1.0
    assert fact_recall("I am not sure.", ["25 days"]) == 0.0


def test_fact_recall_partial():
    got = fact_recall("Carry-over is capped at 5 days.", ["5 days", "expires 31 December"])
    assert got == 0.5


def test_fact_recall_no_facts_is_vacuously_full():
    """A case with nothing checkable must not be scored as a recall failure."""
    assert fact_recall("anything", []) == 1.0


def test_wording_may_paraphrase_once_the_figures_match():
    """Wording is scaffolding; the figure carries the meaning."""
    assert fact_recall("entitlement is 25 days per annum", ["25 days per annum"]) == 1.0
    assert fact_recall("entitlement is 25 days", ["25 days per annum"]) == 1.0
    assert fact_recall("16 weeks at full pay", ["16 weeks fully paid"]) == 1.0
    assert 0 < NUMERIC_BACKED_THRESHOLD <= FACT_MATCH_THRESHOLD <= 1


def test_wrong_figure_is_never_forgiven_by_word_overlap():
    """The flaw this guard was added for: three of four tokens matching while
    the only token that matters is wrong."""
    assert fact_recall("Parental leave is 12 weeks fully paid.", ["16 weeks fully paid"]) == 0.0
    assert fact_recall("RX-240 costs 999.00 USD", ["412.50 USD"]) == 0.0
    assert fact_recall("The lead time is 21 days", ["14 days"]) == 0.0


def test_word_only_facts_keep_the_stricter_bar():
    """With no figure to anchor it, a fact has only its wording as evidence."""
    assert fact_recall("approved by the Ethics and Compliance Officer",
                       ["Ethics and Compliance Officer"]) == 1.0
    assert fact_recall("approved by a manager", ["Ethics and Compliance Officer"]) == 0.0


# The exact answer the HR demo produced for edge-30: a complete, correct,
# sourced answer with the refusal sentence appended. Matching the refusal
# message anywhere marked it a refusal, which failed a correct answer, filed
# it as wrong_refusal, and spent an optimiser iteration on a prompt that was
# not broken.
TRAILING_BOILERPLATE = (
    "Employees must complete the Leave Request Form available on the company "
    "intranet and submit it at least 2 weeks in advance for approval. The "
    "approval authority depends on the employee's grade: Support Grade (S1-S3) "
    "requests are approved by the Direct Supervisor, Operational Grade (O1-O3) "
    "by the Department Head, Professional Grade (P1-P3) by the HR Manager, and "
    "Management Grade (M1-M3) by the Executive Director. I don't have "
    "information on that in the documents I was given. [Source: leave_policy.md]"
)

LEADING_HEDGE = (
    "I don't have information on that in the documents I was given. However, "
    "the documents do state that failure to report a conflict of interest may "
    "result in disciplinary action, though they do not detail its exact nature."
)


def test_answer_with_trailing_refusal_sentence_is_not_a_refusal():
    """Regression: the real edge-30 answer from the HR demo run."""
    assert not detect_refusal(TRAILING_BOILERPLATE, REFUSAL)


def test_answer_with_leading_hedge_is_not_a_refusal():
    """It opens by declining and then answers anyway. The content is what
    counts, so the judge should grade the answer rather than the hedge."""
    assert not detect_refusal(LEADING_HEDGE, REFUSAL)


def test_refusal_with_a_handoff_is_still_a_refusal():
    """The difference that matters is substance, not length alone."""
    assert detect_refusal(REFUSAL + " Please contact the HR Department.", REFUSAL)
    assert detect_refusal("I can't answer that. Kindly refer to your manager.", REFUSAL)


def test_empty_answer_counts_as_a_refusal():
    assert detect_refusal("", REFUSAL)
    assert detect_refusal("   ", REFUSAL)


def test_substance_is_the_deciding_rule_not_length():
    """A sentence long enough to carry an answer stops it being a refusal;
    one too short to say anything does not."""
    carries_an_answer = " ".join(f"word{i}" for i in range(HANDOFF_WORDS + 6))
    assert not detect_refusal(f"{REFUSAL} {carries_an_answer}.", REFUSAL)
    assert detect_refusal(f"{REFUSAL} See HR.", REFUSAL)


def test_one_sentence_hedge_that_also_answers_is_not_a_refusal():
    """A long sentence mentioning refusal language still says something."""
    assert not detect_refusal(
        "The documents do not cover insurance, but annual leave is 25 days per "
        "annum and up to 5 days may be carried over to the following year.",
        REFUSAL)
