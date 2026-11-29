"""The critic-optimizer loop.

The claim that earns trust in this project is "a fix that does not pay for
itself is rolled back, and the loop returns the best definition rather than
the last one". These tests exist so that claim is checked rather than
asserted. Each one fails if the rollback branch in `optimize` is removed.

`run_eval` is replaced with a scripted sequence so the loop's control flow can
be tested without 80 model calls, and so the score trajectory is exact.
"""
import pytest

import forge.optimizer as opt
from forge.schemas import (
    AgentDefinition,
    CaseKind,
    CaseResult,
    EvalCase,
    EvalSet,
    FailureCategory,
    RetrievalConfig,
    Scorecard,
)

TOTAL = 10


def _definition(top_k: int = 5) -> AgentDefinition:
    return AgentDefinition(
        name="Test Agent",
        system_prompt="Answer only from the provided documents." * 2,
        retrieval=RetrievalConfig(strategy="bm25", top_k=top_k),
    )


def _eval_set() -> EvalSet:
    return EvalSet(
        cases=[EvalCase(id=f"c{i}", kind=CaseKind.ANSWERABLE, question="q?")
               for i in range(20)],
        generated_by_prompt="evalgen",
    )


def _results(passed: int, category=FailureCategory.RETRIEVAL_MISS) -> list[CaseResult]:
    out = []
    for i in range(TOTAL):
        ok = i < passed
        out.append(CaseResult(
            case_id=f"c{i}", kind=CaseKind.ANSWERABLE, question="q?", answer="a",
            passed=ok,
            failure_category=FailureCategory.NONE if ok else category,
        ))
    return out


def _scored(passed: int, iteration: int = 0) -> tuple[Scorecard, list[CaseResult]]:
    return Scorecard(iteration=iteration, total=TOTAL, passed=passed), _results(passed)


@pytest.fixture
def scripted(monkeypatch):
    """Replace run_eval with a queue of scores, and stub the runtime."""
    def install(sequence: list[int]):
        queue = list(sequence)
        calls = {"n": 0}

        def fake_run_eval(llm, runtime, eval_set, iteration=0):
            calls["n"] += 1
            return _scored(queue.pop(0), iteration)

        monkeypatch.setattr(opt, "run_eval", fake_run_eval)
        monkeypatch.setattr(opt, "AgentRuntime", lambda *a, **k: object())
        return calls
    return install


def test_fix_that_loses_score_is_rolled_back(scripted):
    """Baseline 50%, the fix makes it 40%: keep the baseline definition."""
    scripted([4, 4, 4])
    definition = _definition(top_k=5)
    best, logs, scorecard, _ = opt.optimize(
        None, definition, [], _eval_set(), baseline=_scored(5),
        max_iterations=1)

    assert scorecard.passed == 5, "returned the worse score instead of the better one"
    assert best.retrieval.top_k == 5, "kept a fix that lowered the score"
    assert len(logs) == 1
    assert "did not pay for itself" in logs[0].stopped_reason
    assert logs[0].scorecard_after.passed == 4, "the failed attempt must still be logged"


def test_fix_that_gains_score_is_kept(scripted):
    scripted([8])
    best, logs, scorecard, _ = opt.optimize(
        None, _definition(top_k=5), [], _eval_set(), baseline=_scored(5),
        max_iterations=1)

    assert scorecard.passed == 8
    assert best.retrieval.top_k == 9, "the top_k widening was not retained"
    assert logs[0].stopped_reason is None or logs[0].stopped_reason == ""
    assert logs[0].delta == pytest.approx(0.3)


def test_loop_returns_best_not_last(scripted):
    """Up 50->80, then down to 60. The 80% definition must come back."""
    scripted([8, 6, 6])
    best, logs, scorecard, _ = opt.optimize(
        None, _definition(top_k=5), [], _eval_set(), baseline=_scored(5),
        max_iterations=3)

    assert scorecard.passed == 8, "returned the last definition rather than the best"
    assert best.retrieval.top_k == 9, "regressed past the best definition"
    assert len(logs) == 2
    assert "did not pay for itself" in logs[1].stopped_reason


def test_baseline_is_not_re_evaluated(scripted):
    """Passing a baseline in must save the duplicate scoring pass."""
    calls = scripted([8])
    opt.optimize(None, _definition(), [], _eval_set(), baseline=_scored(5),
                 max_iterations=1)
    assert calls["n"] == 1, "re-scored an unchanged agent"


def test_perfect_baseline_does_nothing(scripted):
    scripted([])
    best, logs, scorecard, _ = opt.optimize(
        None, _definition(top_k=5), [], _eval_set(), baseline=_scored(TOTAL))
    assert scorecard.passed == TOTAL
    assert best.retrieval.top_k == 5
    assert "nothing to fix" in logs[0].stopped_reason


def test_dominant_category_follows_causal_order():
    """On a tie, retrieval must be fixed before the prompt: a retrieval miss
    presents as a prompt defect downstream, so the reverse order burns an
    iteration fixing a symptom."""
    tied = _results(0, FailureCategory.RETRIEVAL_MISS)[:5] + \
        _results(0, FailureCategory.PROMPT_DEFECT)[5:]
    assert opt.dominant_category(tied) == FailureCategory.RETRIEVAL_MISS

    prompt_heavy = _results(0, FailureCategory.RETRIEVAL_MISS)[:2] + \
        _results(0, FailureCategory.PROMPT_DEFECT)[2:]
    assert opt.dominant_category(prompt_heavy) == FailureCategory.PROMPT_DEFECT

    assert opt.dominant_category(_results(TOTAL)) is None


def test_retrieval_escalates_top_k_then_strategy_then_chunks():
    """Cheapest, most reversible lever first."""
    d = _definition(top_k=5)
    opt._fix_retrieval(d, _results(0))
    assert d.retrieval.top_k == 9 and d.retrieval.strategy == "bm25"

    opt._fix_retrieval(d, _results(0))
    assert d.retrieval.top_k == 12

    opt._fix_retrieval(d, _results(0))
    assert d.retrieval.strategy == "hybrid", "strategy switch should come after top_k caps"

    before = d.retrieval.chunk_size
    opt._fix_retrieval(d, _results(0))
    assert d.retrieval.chunk_size > before
    assert d.retrieval.chunk_overlap < d.retrieval.chunk_size
