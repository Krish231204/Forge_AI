"""Core requirement 4: generate the evaluation set from the documents.

The spec is explicit that the set must be generated rather than hand-written,
and that the generation prompts are committed. Both hold here: every case
comes out of `prompts/evalgen.md` run against real document excerpts.

The hard part is not producing 20 questions. It is producing 20 *checkable*
ones. A generated case whose `expected_facts` are vague ("a reasonable
period") cannot be graded automatically, so the whole eval set quietly
degrades into measuring nothing. `_is_checkable` drops those, and generation
over-asks so that dropping still clears the required 20.
"""
from __future__ import annotations

import re

from pydantic import BaseModel, Field

from forge import prompts
from forge.docs import Document, corpus_summary
from forge.judge import fact_recall
from forge.llm import LLM, LLMError
from forge.schemas import CaseKind, EvalCase, EvalSet, Requirements

# Rough target mix. Out-of-scope cases matter more than their count suggests:
# they are the only thing that catches an agent which answers everything
# confidently, which is the default failure of a small model.
DEFAULT_MIX = {CaseKind.ANSWERABLE: 12, CaseKind.OUT_OF_SCOPE: 6, CaseKind.EDGE: 6}

_VAGUE = re.compile(
    r"^(a |an |the )?(reasonable|appropriate|various|several|some|many|"
    r"standard|normal|typical|relevant|certain)\b",
    re.IGNORECASE,
)


class _CaseBatch(BaseModel):
    cases: list[EvalCase] = Field(default_factory=list)


def _facts_are_in_the_corpus(case: EvalCase, corpus_text: str) -> bool:
    """Every expected fact must be recallable from the documents themselves.

    The check runs the judge's own `fact_recall` against the full corpus, with
    the corpus standing in for the answer. If a fact cannot be recovered from
    the documents under the exact metric used to grade answers, then no
    correct answer can satisfy it and the case is unpassable by construction.

    This matters more than it looks. The prompt tells the model to copy facts
    from the excerpt it was shown, but that is a negative instruction with
    nothing to contradict it -- the same shape as the bug that broke the
    groundability guard. A single invented figure does not just cost one case:
    the agent answers correctly, the judge marks it wrong, the failure is
    categorised as a hallucination, and the optimizer spends one of its three
    iterations repairing a prompt that was never broken.
    """
    return all(fact_recall(corpus_text, [f]) == 1.0 for f in case.expected_facts)


def _is_checkable(case: EvalCase, doc_names: set[str], corpus_text: str = "") -> bool:
    """Keep only cases an automated judge can actually grade."""
    if case.must_refuse or case.kind == CaseKind.OUT_OF_SCOPE:
        return bool(case.question.strip())

    if not case.expected_facts:
        return False
    # A fact that is a vague qualifier cannot be string-matched or judged.
    for fact in case.expected_facts:
        f = fact.strip()
        if len(f) < 2 or _VAGUE.match(f):
            return False
    # Hallucinated filenames are common; a wrong expected_source would make a
    # correct answer look like a retrieval miss forever.
    if case.expected_source and case.expected_source not in doc_names:
        case.expected_source = None
    if corpus_text and not _facts_are_in_the_corpus(case, corpus_text):
        return False
    return bool(case.question.strip())


def _generate_batch(
    llm: LLM,
    kind: CaseKind,
    n: int,
    reqs: Requirements,
    docs: list[Document],
) -> list[EvalCase]:
    prompt = prompts.load("evalgen")
    system, user = prompt.render(
        kind=kind.value,
        n=n,
        scope=reqs.scope,
        refuse="\n".join(f"- {t}" for t in reqs.must_refuse_topics) or "(none stated)",
        corpus=corpus_summary(docs, max_chars=6000),
    )
    try:
        batch = llm.structured(system, user, _CaseBatch, temperature=0.4)
    except LLMError:
        return []

    doc_names = {d.name for d in docs}
    corpus_text = "\n".join(d.text for d in docs)
    out: list[EvalCase] = []
    for i, case in enumerate(batch.cases, start=1):
        case.kind = kind
        case.must_refuse = kind == CaseKind.OUT_OF_SCOPE or case.must_refuse
        if case.must_refuse:
            case.expected_facts = []
        if not case.id or not case.id.startswith(kind.value):
            case.id = f"{kind.value}-{i}"
        if _is_checkable(case, doc_names, corpus_text):
            out.append(case)
    return out


def generate_eval_set(
    llm: LLM,
    reqs: Requirements,
    docs: list[Document],
    mix: dict[CaseKind, int] | None = None,
    minimum: int = 20,
) -> EvalSet:
    """Generate, filter, and top up until the floor is met.

    Over-asks by ~50% per kind because the checkability filter discards a
    real fraction of what a 7B model produces. If the floor still isn't met
    after a top-up round, this raises rather than returning 14 cases and
    letting the run report a score computed over a short exam.
    """
    mix = mix or DEFAULT_MIX
    collected: list[EvalCase] = []

    for kind, target in mix.items():
        collected.extend(_generate_batch(llm, kind, int(target * 1.5), reqs, docs))

    if len(collected) < minimum:
        deficit = minimum - len(collected)
        collected.extend(
            _generate_batch(llm, CaseKind.ANSWERABLE, deficit + 4, reqs, docs)
        )

    # De-duplicate near-identical questions; a 7B model repeats itself and a
    # duplicated case inflates the score by double-counting one behaviour.
    seen: set[str] = set()
    unique: list[EvalCase] = []
    for case in collected:
        key = re.sub(r"[^a-z0-9 ]", "", case.question.lower()).strip()
        if key and key not in seen:
            seen.add(key)
            unique.append(case)

    for i, case in enumerate(unique, start=1):
        case.id = f"{case.kind.value}-{i}"

    if len(unique) < minimum:
        raise LLMError(
            f"could only generate {len(unique)} checkable eval cases, below the "
            f"required {minimum}. The corpus may be too small or too thin for "
            f"this brief."
        )

    return EvalSet(cases=unique, generated_by_prompt=prompts.load("evalgen").path)
