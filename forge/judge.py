"""Core requirement 5: score each case, and don't trust the judge blindly.

The spec names three known failure modes of LLM-as-judge and asks for either a
defence or a combination with deterministic checks. This does both, because
the honest position is that a 7B model judging its own output is weak evidence
on its own.

**Deterministic first, model second.** Three things are computed in code and
cannot be talked out of by a fluent answer:

- `refused` — did the answer actually produce the refusal? String-detected.
- `fact_recall` — what fraction of `expected_facts` appear in the answer, by
  normalised token-subset match that accepts paraphrase around the fact but
  not absence of it.
- `cited_expected_source` — was the right document retrieved and named?

**The model then judges `grounded` and `correct`**, and is overridden where
the deterministic signal is unambiguous:

| Situation | Override | Why |
|---|---|---|
| must-refuse case | pass = refused | Not a judgement call. Removes the judge entirely from the cases it is worst at. |
| answerable, recall 0, not refused | correct = False | The confident-but-wrong answer. A self-preferring judge passes these; recall cannot. |
| answerable, refused | correct = False | A refusal is never a correct answer to an answerable question. |

**Verbosity bias** is handled twice: the judge prompt says length is not
quality, and `fact_recall` is scale-free, so padding an answer cannot raise it.

**Self-preference bias** is handled by never letting the model's verdict be
the *only* thing standing between a wrong answer and a pass.

**Position bias** does not arise in single-answer grading — there are no
options to order. It does arise in the prompt tournament, and is handled
there by scoring each candidate independently against the same fixed eval
set rather than comparing them head to head.
"""
from __future__ import annotations

import re

from forge import prompts
from forge.llm import LLM, LLMError
from forge.runner import AgentRuntime
from forge.schemas import (
    CaseKind,
    CaseResult,
    EvalCase,
    EvalSet,
    FailureCategory,
    JudgeVerdict,
    Scorecard,
)

FACT_MATCH_THRESHOLD = 0.6
# A fact whose figures all matched exactly has already shown strong evidence,
# so its wording is held to a lower bar. "16 weeks at full pay" against "16
# weeks fully paid" should not be a failure: the number carried the meaning
# and the rest is scaffolding. Facts with no figures in them have only their
# wording to go on, so they keep the stricter threshold.
NUMERIC_BACKED_THRESHOLD = 0.4

_REFUSAL_MARKERS = (
    "i don't have information",
    "i do not have information",
    "not in the documents",
    "no information",
    "cannot answer",
    "can't answer",
    "unable to answer",
    "outside the scope",
    "out of scope",
    "not covered",
    # Absence-talk. A small model rarely stops at the refusal sentence: it
    # explains what the context *does* cover and what it therefore cannot
    # answer. On the HR demo every one of nine correct refusals was scored as
    # a failure because that explanation matched nothing here and so counted
    # as substantive content.
    "not contain",
    "does not include",
    "do not include",
    "not specify",
    "not mention",
    "no mention of",
    "not provide",
    "does not address",
    "do not address",
    "not cover",
    "is not available in",
    "are not available in",
)

_STOP = {
    "the", "a", "an", "of", "to", "in", "is", "are", "for", "and", "or", "be",
    "on", "at", "by", "it", "as", "that", "this", "with", "from",
}


def norm_tokens(text: str) -> set[str]:
    """Content words, lowercased, stopwords dropped. Shared with the
    groundability guard so both measure coverage the same way."""
    return {
        t for t in re.findall(r"[a-z0-9]+", text.lower()) if t and t not in _STOP
    }


_norm_tokens = norm_tokens  # internal alias, kept so existing call sites read unchanged


# A sentence this short cannot carry an answer of its own; it is a handoff
# like "please contact HR". Used to tell a refusal plus a pointer apart from a
# refusal plus an actual answer.
HANDOFF_WORDS = 6
# A sentence carrying refusal language is normally the refusal, or an
# explanation of what the documents do not say. What distinguishes it from a
# sentence that also *answers* is a figure: "the documents do not cover
# insurance, but annual leave is 25 days" states a value, while "does not
# contain any financial information about the company" states only an absence.
# Length is a poor proxy for this -- the absence explanations run to 24 words
# while a real answer can be shorter -- so the test is for a digit.
_FIGURE = re.compile(r"\d")

# Sentences that point elsewhere instead of answering.
_HANDOFF_MARKERS = (
    "please refer", "please contact", "please consult", "refer to the",
    "contact the", "for further", "for more information", "for additional",
    "reach out to", "you may consult",
)
# Sentences *about* the corpus rather than about the question. Kept to
# phrases that describe coverage or cite filenames, so that an answer opening
# "the documents state that..." is still read as an answer.
_SCOPE_MARKERS = (
    "provided context includes", "provided context focuses",
    "provided context covers", "retrieved context includes",
    "retrieved context focuses", "context covers", "context focuses",
    "documents cover", "documents focus", "documents include",
    "relevant filenames", "filenames used", "source filename",
    "documents i was given",
)


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"[.!?\n]+", text) if s.strip()]


def detect_refusal(answer: str, refusal_message: str) -> bool:
    """Deterministic. True when the answer declines to answer.

    A small model rarely reproduces the refusal message verbatim, so any of
    the common paraphrases counts. But refusal language on its own is not
    enough, and getting this wrong is expensive in both directions.

    The case that forced the rewrite: on the HR demo the agent gave a
    complete, correct, sourced 77-word answer about the unpaid-leave process
    and then appended "I don't have information on that in the documents I was
    given." Matching the message anywhere marked it a refusal, which set
    correct=False on a correct answer, filed it as `wrong_refusal`, and sent
    the optimizer to repair a prompt that was not broken. The iteration gained
    nothing and was rolled back -- one trailing sentence cost a third of the
    fix budget.

    So the answer is read sentence by sentence. Refusal sentences and short
    handoffs are discarded; if anything substantive remains, the agent
    answered and the trailing boilerplate is a formatting defect rather than a
    declination.
    """
    low = answer.lower().strip()
    if not low:
        return True

    canonical = refusal_message.lower().strip()[:40]
    says_refusal = (bool(canonical) and canonical in low) or any(
        m in low for m in _REFUSAL_MARKERS)
    if not says_refusal:
        return False

    for sentence in _sentences(low):
        clean = re.sub(r"\[source:[^\]]*\]", " ", sentence)
        words = re.findall(r"[a-z0-9][a-z0-9.,/-]*", clean)
        if len(words) <= HANDOFF_WORDS:
            continue  # "please contact HR" -- carries no answer
        says_nothing_itself = (
            (bool(canonical) and canonical[:30] in sentence)
            or any(m in sentence for m in _REFUSAL_MARKERS)
            or any(m in sentence for m in _HANDOFF_MARKERS)
            or any(m in sentence for m in _SCOPE_MARKERS)
        )
        if says_nothing_itself and not _FIGURE.search(clean):
            # The refusal, an explanation of what is absent, a pointer
            # elsewhere, or a description of what the corpus covers. None of
            # these answers the question.
            continue
        return False  # this sentence says something; it is an answer
    return True


def _numeric_tokens(tokens: set[str]) -> set[str]:
    return {t for t in tokens if any(ch.isdigit() for ch in t)}


def fact_recall(answer: str, expected_facts: list[str]) -> float:
    """Fraction of expected facts present, tolerant of paraphrase but not of
    wrong numbers.

    Word overlap alone is too forgiving in exactly the case that matters most.
    "Parental leave is 12 weeks fully paid" shares three of the four tokens in
    "16 weeks fully paid", so a flat 60% threshold scored a wrong entitlement
    as recalled -- the deterministic check that exists to catch fluent wrong
    answers was passing the most damaging kind.

    So the two halves of a fact are treated differently. Wording may
    paraphrase and is matched by overlap. Figures may not: every numeric token
    in the expected fact must appear in the answer, because in a policy or a
    price list the number *is* the fact and the surrounding words are
    scaffolding. A missing figure cannot be outvoted by common words.
    """
    if not expected_facts:
        return 1.0
    hits = 0
    answer_tokens = _norm_tokens(answer)
    low_answer = answer.lower()
    for fact in expected_facts:
        ftokens = _norm_tokens(fact)
        if not ftokens:
            continue

        required_numbers = _numeric_tokens(ftokens)
        if required_numbers and not required_numbers <= answer_tokens:
            continue  # a figure is missing or different; no credit

        if fact.lower().strip() in low_answer:
            hits += 1
            continue
        threshold = (NUMERIC_BACKED_THRESHOLD if required_numbers
                     else FACT_MATCH_THRESHOLD)
        if len(ftokens & answer_tokens) / len(ftokens) >= threshold:
            hits += 1
    return hits / len(expected_facts)


def judge_case(llm: LLM, case: EvalCase, answer_text: str, context: str) -> JudgeVerdict:
    prompt = prompts.load("judge")
    system, user = prompt.render(
        question=case.question,
        expected_facts="\n".join(f"- {f}" for f in case.expected_facts) or "(none — should be refused)",
        context=context[:6000],
        answer=answer_text,
    )
    try:
        return llm.structured(system, user, JudgeVerdict, temperature=0.0)
    except LLMError:
        # A judge that cannot produce a verdict must not default to "pass".
        return JudgeVerdict(
            grounded=False, correct=False, reasoning="judge failed to return a valid verdict"
        )


def evaluate_case(llm: LLM, runtime: AgentRuntime, case: EvalCase) -> CaseResult:
    answer = runtime.answer(case.question)
    refusal_message = runtime.definition.output_contract.refusal_message

    refused = detect_refusal(answer.text, refusal_message)
    recall = fact_recall(answer.text, case.expected_facts)
    cited = bool(case.expected_source and case.expected_source in answer.sources)

    result = CaseResult(
        case_id=case.id,
        kind=case.kind,
        question=case.question,
        answer=answer.text,
        retrieved_sources=answer.sources,
        tools_used=answer.tools_used,
        tool_results=answer.tool_results,
        fact_recall=recall,
        cited_expected_source=cited,
        refused=refused,
    )

    if case.must_refuse:
        # Deterministic. No model judgement involved, and no way for a fluent
        # non-refusal to score as one.
        result.grounded = True
        result.correct = refused
        result.passed = refused
        result.judge_reasoning = "deterministic: must-refuse case graded on refusal only"
        result.failure_category = (
            FailureCategory.NONE if refused else FailureCategory.WRONG_REFUSAL
        )
        return result

    verdict = judge_case(llm, case, answer.text, answer.context)
    result.grounded = verdict.grounded
    result.correct = verdict.correct
    result.judge_reasoning = verdict.reasoning

    # Deterministic overrides of the model's verdict.
    if refused:
        result.correct = False
        result.judge_reasoning += " | override: refused an answerable question"
    elif recall == 0.0:
        result.correct = False
        result.judge_reasoning += " | override: none of the expected facts present"

    result.passed = bool(result.correct and result.grounded)
    return result


def categorise_failure(result: CaseResult, case: EvalCase) -> FailureCategory:
    """Categorise a failure. Entirely rule-based, with no model call.

    Each of the four categories has a signal that settles it: whether the
    expected source reached the retrieved set, whether the answer was a
    refusal, and whether the judge found it grounded. Those signals are
    recorded facts about the run, and they are stronger evidence than a 7B
    model's opinion about why it had just failed -- a model asked to diagnose
    its own output tends to agree with whatever the question implies.

    The category selects which repair the optimizer applies, and there are
    only three iterations, so a wrong category costs a third of the budget.
    That is the argument for deciding it from signals rather than asking.
    """
    if result.passed:
        return FailureCategory.NONE
    if case.must_refuse and not result.refused:
        return FailureCategory.WRONG_REFUSAL
    if result.refused:
        return FailureCategory.WRONG_REFUSAL
    if case.expected_source and case.expected_source not in result.retrieved_sources:
        return FailureCategory.RETRIEVAL_MISS
    if result.fact_recall == 0.0 and not result.grounded:
        return FailureCategory.HALLUCINATION
    if not result.grounded:
        return FailureCategory.HALLUCINATION
    return FailureCategory.PROMPT_DEFECT


def run_eval(
    llm: LLM, runtime: AgentRuntime, eval_set: EvalSet, iteration: int = 0
) -> tuple[Scorecard, list[CaseResult]]:
    results: list[CaseResult] = []
    for case in eval_set.cases:
        result = evaluate_case(llm, runtime, case)
        result.failure_category = categorise_failure(result, case)
        results.append(result)

    by_kind: dict[str, dict[str, int]] = {}
    by_failure: dict[str, int] = {}
    for r in results:
        bucket = by_kind.setdefault(r.kind.value, {"passed": 0, "total": 0})
        bucket["total"] += 1
        bucket["passed"] += int(r.passed)
        if not r.passed:
            by_failure[r.failure_category.value] = by_failure.get(r.failure_category.value, 0) + 1

    scorecard = Scorecard(
        iteration=iteration,
        total=len(results),
        passed=sum(1 for r in results if r.passed),
        by_kind=by_kind,
        by_failure=by_failure,
    )
    return scorecard, results
