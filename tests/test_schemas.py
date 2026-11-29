import pytest
from pydantic import ValidationError

from forge.schemas import CaseKind, EvalCase, EvalSet, RetrievalConfig


def test_overlap_must_be_smaller_than_chunk():
    with pytest.raises(ValidationError):
        RetrievalConfig(chunk_size=400, chunk_overlap=400)
    assert RetrievalConfig(chunk_size=400, chunk_overlap=399).chunk_overlap == 399


def test_eval_set_enforces_twenty_cases():
    """The spec requires at least 20 cases; a short set must not be accepted."""
    cases = [EvalCase(id=f"c{i}", kind=CaseKind.ANSWERABLE, question="q?")
             for i in range(19)]
    with pytest.raises(ValidationError):
        EvalSet(cases=cases, generated_by_prompt="evalgen")
    cases.append(EvalCase(id="c19", kind=CaseKind.ANSWERABLE, question="q?"))
    assert len(EvalSet(cases=cases, generated_by_prompt="evalgen").cases) == 20
