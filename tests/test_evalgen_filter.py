"""The checkability filter.

The eval set defines every number the factory reports, so a case the corpus
cannot satisfy is worse than a missing case: the agent answers correctly, the
judge marks it wrong, the failure is categorised as a hallucination, and the
optimizer spends one of three iterations repairing a prompt that was fine.
"""
from pathlib import Path

from forge.docs import load_folder
from forge.evalgen import _facts_are_in_the_corpus, _is_checkable
from forge.schemas import CaseKind, EvalCase

ROOT = Path(__file__).resolve().parent.parent
DOCS = {"leave_policy.md", "conduct_and_travel.md"}


def _case(**kw):
    base = dict(id="answerable-1", kind=CaseKind.ANSWERABLE, question="How much leave?")
    base.update(kw)
    return EvalCase(**base)


CORPUS = "\n".join(d.text for d in load_folder(ROOT / "demos/hr/documents"))


def test_fact_really_in_the_corpus_is_kept():
    assert _facts_are_in_the_corpus(_case(expected_facts=["25 days"]), CORPUS)


def test_invented_fact_is_rejected():
    """The exact failure this guard exists for: a plausible figure the
    documents do not contain."""
    assert not _facts_are_in_the_corpus(
        _case(expected_facts=["47 days per annum"]), CORPUS)


def test_case_with_invented_fact_is_dropped():
    case = _case(expected_facts=["25 days", "911 weeks fully paid"])
    assert not _is_checkable(case, DOCS, CORPUS)


def test_case_with_real_facts_survives():
    case = _case(expected_facts=["25 days"], expected_source="leave_policy.md")
    assert _is_checkable(case, DOCS, CORPUS)


def test_vague_fact_still_dropped():
    assert not _is_checkable(_case(expected_facts=["a reasonable period"]), DOCS, CORPUS)


def test_hallucinated_source_is_cleared_not_fatal():
    """A wrong filename would look like a permanent retrieval miss, so it is
    removed while the case itself is kept."""
    case = _case(expected_facts=["25 days"], expected_source="does_not_exist.md")
    assert _is_checkable(case, DOCS, CORPUS)
    assert case.expected_source is None


def test_refusal_cases_skip_the_fact_check():
    """An out-of-scope case has no facts to find; requiring them would
    discard exactly the cases that catch an over-confident agent."""
    case = _case(kind=CaseKind.OUT_OF_SCOPE, must_refuse=True, expected_facts=[])
    assert _is_checkable(case, DOCS, CORPUS)


def test_filter_is_a_no_op_without_corpus_text():
    """Back-compatible: callers that pass no corpus keep the old behaviour."""
    assert _is_checkable(_case(expected_facts=["47 days per annum"]), DOCS)
