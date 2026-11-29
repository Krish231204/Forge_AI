"""Core requirement 7: the honest report.

The spec's framing is "a factory that claims 100% is suspicious; a factory
that explains its 78% is hired". So these tests check the properties that make
the report honest rather than its prose: failures appear before the score
breakdown, a perfect score is presented as a warning, and the section that
tells the reader how to distrust the number is always present.
"""
from forge.report import build_report
from forge.schemas import (
    AgentDefinition,
    CaseKind,
    CaseResult,
    EvalCase,
    EvalSet,
    FailureCategory,
    GroundabilityFlag,
    Requirements,
    RetrievalConfig,
    RunArtifacts,
    Scorecard,
)


def _artifacts(passed: int, total: int, flags=None) -> tuple[RunArtifacts, list, EvalSet]:
    cases = [EvalCase(id=f"c{i}", kind=CaseKind.ANSWERABLE, question=f"q{i}?")
             for i in range(total)]
    eval_set = EvalSet(cases=cases + [
        EvalCase(id=f"pad{i}", kind=CaseKind.ANSWERABLE, question="q?")
        for i in range(max(0, 20 - total))], generated_by_prompt="evalgen")

    results = []
    for i in range(total):
        ok = i < passed
        results.append(CaseResult(
            case_id=f"c{i}", kind=CaseKind.ANSWERABLE, question=f"q{i}?",
            answer="Parental leave is 12 weeks." if not ok else "ok",
            passed=ok, fact_recall=1.0 if ok else 0.0,
            judge_reasoning="wrong figure | override: none of the expected facts present"
            if not ok else "fine",
            failure_category=FailureCategory.NONE if ok else FailureCategory.HALLUCINATION,
        ))

    reqs = Requirements(
        agent_name="A", scope="s", audience="a", tone="formal",
        must_answer_topics=["leave"],
        groundability_flags=flags or [],
        clarifying_answers=["(unattended run: no requester available; inferred from documents)"],
    )
    definition = AgentDefinition(
        name="Test Agent", system_prompt="Answer only from context." * 3,
        retrieval=RetrievalConfig())
    artifacts = RunArtifacts(
        brief="a brief", requirements=reqs,
        initial_definition=definition, final_definition=definition,
        eval_set=eval_set, iterations=[],
        final_scorecard=Scorecard(iteration=0, total=total, passed=passed),
        model="qwen2.5:7b", elapsed_seconds=42.0,
    )
    return artifacts, results, eval_set


def test_failures_come_before_the_breakdown():
    """A reader must meet the failures before the summary tables."""
    a, r, e = _artifacts(passed=15, total=20)
    md = build_report(a, r, e)
    assert md.index("## What still fails") < md.index("## Breakdown by case type")


def test_a_perfect_score_is_reported_as_suspicious():
    a, r, e = _artifacts(passed=20, total=20)
    md = build_report(a, r, e)
    assert "suspicion" in md.lower()


def test_trust_section_is_always_present():
    for passed in (0, 10, 20):
        a, r, e = _artifacts(passed=passed, total=20)
        md = build_report(a, r, e)
        assert "How much to trust this score" in md
        assert "model-generated" in md


def test_overrides_are_counted_not_just_mentioned():
    """The count comes from the judge's own marker, so it cannot drift from
    what actually happened."""
    a, r, e = _artifacts(passed=15, total=20)
    md = build_report(a, r, e)
    assert "overrode the LLM judge on 5 case(s)" in md


def test_failing_answers_are_quoted():
    a, r, e = _artifacts(passed=19, total=20)
    md = build_report(a, r, e)
    assert "Parental leave is 12 weeks" in md


def test_groundability_flags_are_surfaced():
    flags = [GroundabilityFlag(topic="Medical insurance claims",
                               why_ungrounded="no supporting text", severity="blocking")]
    a, r, e = _artifacts(passed=18, total=20, flags=flags)
    md = build_report(a, r, e)
    assert "Medical insurance claims" in md
    assert "blocking" in md


def test_unattended_run_is_disclosed():
    """Nobody answered the clarifying questions; the report must say so."""
    a, r, e = _artifacts(passed=18, total=20)
    md = build_report(a, r, e)
    assert "unattended run" in md.lower()


def _with_tools(tools, used_by_case):
    """Build artifacts whose results record which tools each case invoked."""
    a, r, e = _artifacts(passed=18, total=20)
    a.final_definition.tools = tools
    for case_result, used in zip(r, used_by_case):
        case_result.tools_used = used
    return a, r, e


def test_report_counts_cases_that_actually_invoked_each_tool():
    """"Attached" and "used" are different claims; only the second is
    evidence that tool selection did anything."""
    a, r, e = _with_tools(["csv_lookup", "calculator"],
                          [["csv_lookup"], ["csv_lookup", "calculator"]] + [[]] * 18)
    md = build_report(a, r, e)
    assert "| `csv_lookup` | 2 / 20 |" in md
    assert "| `calculator` | 1 / 20 |" in md


def test_an_attached_but_unused_tool_is_called_a_defect():
    """Over-attachment is scored against the factory by the spec, so the
    report must not present it neutrally."""
    a, r, e = _with_tools(["weather"], [[]] * 20)
    md = build_report(a, r, e)
    assert "attached and never invoked" in md
    assert "defect" in md


def test_no_tools_attached_is_reported_as_correct_for_a_prose_corpus():
    a, r, e = _with_tools([], [[]] * 20)
    md = build_report(a, r, e)
    assert "None attached, none invoked" in md
    assert "correct outcome" in md
