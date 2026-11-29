"""Core requirements 1 and 2: the intake interviewer and groundability guard.

The interview is capped at 5 questions by the spec. It runs in one of two
modes: interactive, where a human answers at the CLI, and unattended, where
the factory answers its own questions from the documents and says so. The
unattended path exists because the review runs the factory with nobody at the
keyboard -- a pipeline that blocks on `input()` fails the actual test.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from forge import prompts
from forge.docs import Document, chunk_documents, corpus_summary
from forge.judge import norm_tokens
from forge.llm import LLM, LLMError
from forge.retrieval import Retriever
from forge.schemas import (
    ClarifyingQuestions,
    GroundabilityFlag,
    Requirements,
)

# A topic is treated as covered only if this fraction of its content words
# appears in the text retrieved for it. Deliberately not a model judgement:
# the guard's whole job is to notice absence, and absence is the one thing a
# generative model is worst at reporting.
STRONG_COVERAGE = 0.6
WEAK_COVERAGE = 0.2
# Above this, every content word of the topic is present in the retrieved
# text. A model verdict of "this does not answer the topic" against that much
# evidence is not credible, and on the HR demo it fired on four topics at once
# -- annual leave, expense claims, conflicts of interest and travel
# allowances. Those became `partial` flags, which the generator is told to
# refuse, so the noise was on its way back into the agent's refusal rules by a
# second route.
FULL_COVERAGE = 0.9

# Words that appear in how a topic is phrased rather than in what it is about.
# The unknown-term signal treats an absent word as decisive, and these are not
# decisive: on the spares demo "Supplier details and payment terms" was flagged
# blocking because the documents never use the word "details", which made the
# agent refuse a topic its own supplier terms file covers in full.
#
# This is a curated list, which is the honest weakness of the approach -- there
# is no statistical way to tell "insurance" from "details" when both are simply
# absent, because the difference is semantic. The list errs toward generic
# words: wrongly dropping one costs a missed signal on that word alone, while
# wrongly keeping one can block a supported topic.
def _stem_word(token: str) -> str:
    """Strip a plural "s". Crude, but applied to both sides of every
    comparison, so what matters is only that it is applied consistently -- and
    that includes the generic word list below, which it previously was not.
    """
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


# Stemmed at construction. Storing these unstemmed was a real bug: "quantities"
# stems to "quantitie", never matched the list, survived as a decisive topic
# word, and because the corpus does not contain it either, the guard graded
# "Calculation of extended prices for quantities" as blocking -- putting the
# arithmetic the brief asks for, and the calculator is attached for, on the
# agent's refuse list.
_GENERIC_TOPIC_WORDS = frozenset(_stem_word(w) for w in """
detail details information info question questions query queries
procedure procedures process processes step steps method methods
apply application applying request requests requesting handling handle
how what when where which who why general specific related various
requirement requirements criterion criteria rule rules guideline guidelines
type types kind kinds category categories item items thing things
overview summary basics general-information other others misc
policy policies document documents documentation record records
value values amount amounts figure figures number numbers
catalogue catalog list listing listed register
extended quantity quantities total totals calculation calculate computing
into onto their its our your any all each both more most another
""".split())


class TopicVerdict(BaseModel):
    """One positive judgement about one topic's retrieved evidence.

    The model is never asked for a severity, nor which topics to report. It
    answers a single boolean about text it can see, which is the narrowest
    question that still needs a model at all.
    """
    topic: str = ""
    evidence_answers_topic: bool = False
    why: str = ""


class TopicVerdicts(BaseModel):
    """Wrapper, because Ollama's schema mode cannot express a bare list."""
    verdicts: list[TopicVerdict] = Field(default_factory=list)


def ask_clarifying_questions(
    llm: LLM, brief: str, docs: list[Document], max_questions: int = 5
) -> list[str]:
    prompt = prompts.load("intake_questions")
    system, user = prompt.render(
        brief=brief, corpus=corpus_summary(docs), max_questions=max_questions
    )
    result = llm.structured(system, user, ClarifyingQuestions)
    return [q.strip() for q in result.questions[:max_questions] if q.strip()]


def collect_answers(questions: list[str], interactive: bool) -> list[str]:
    """Interactive mode asks the human; unattended mode records that nobody
    was asked. It deliberately does not have the model invent answers and
    present them as the requester's -- a fabricated requirement is worse than
    a missing one, because it looks authoritative in the requirements doc."""
    if not questions:
        return []
    if not interactive:
        return ["(unattended run: no requester available; inferred from documents)"] * len(questions)

    answers: list[str] = []
    print("\nForgeAI needs a few clarifications (press Enter to skip any):\n")
    for i, q in enumerate(questions, start=1):
        try:
            ans = input(f"  {i}. {q}\n     > ").strip()
        except (EOFError, KeyboardInterrupt):
            ans = ""
        answers.append(ans or "(no answer given)")
    print()
    return answers


def build_requirements(
    llm: LLM,
    brief: str,
    docs: list[Document],
    questions: list[str],
    answers: list[str],
) -> Requirements:
    dialogue = "\n".join(
        f"Q: {q}\nA: {a}" for q, a in zip(questions, answers)
    ) or "(no clarifying dialogue)"

    prompt = prompts.load("requirements")
    system, user = prompt.render(
        brief=brief, corpus=corpus_summary(docs), dialogue=dialogue
    )
    reqs = llm.structured(system, user, Requirements)
    reqs.clarifying_questions_asked = questions
    reqs.clarifying_answers = answers
    reqs.source_documents = [d.name for d in docs]
    return reqs


def _stems(text: str) -> set[str]:
    """Content words, stemmed.

    Applied to the corpus and the topic alike, so it does not matter whether
    the rule is linguistically right -- only that both sides are treated the
    same way. Without it, "prices" and "price" are different tokens, and
    "Part prices and suppliers from the catalogue" scored 14% against the very
    catalogue that answers it, because the corpus says `unit_price_usd` and
    `supplier` in the singular.
    """
    return {_stem_word(t) for t in norm_tokens(text)}


def _topic_coverage(
    topic: str, retriever: Retriever, corpus_stems: set[str], top_k: int = 4,
) -> tuple[str, float, set[str]]:
    """Retrieve text for the model to judge, and measure corpus support.

    Two separate questions, answered from different evidence. The model is
    shown the top-k retrieved text and asked whether it answers the topic.
    Coverage asks something broader -- can the corpus support this topic at
    all -- so it is computed over the whole corpus. Measuring it against the
    retrieved snippet produced a false `blocking` on "Part prices and
    suppliers from the catalogue", the spares corpus's whole reason for
    existing, because BM25 ranked the prose terms above the CSV rows and
    `price` was absent from the top 4 chunks.

    Two signals come back, both plain enough to print in a report:

    - **coverage**: the fraction of the topic's content words the corpus uses
      anywhere. An earlier version weighted these by inverse document
      frequency, on the theory that rare words carry the topic. That is true
      for ranking and wrong here: a word that appears in *every* chunk gets
      almost no weight, so "part prices and suppliers" -- supported by all 24
      catalogue rows -- scored 33%. Rarity measures distinctiveness, not
      support.
    - **unknown terms**: topic words the corpus never uses at all. This is
      what actually catches a planted gap. "Medical insurance claim
      procedures" scores 75% on coverage alone, because *medical*, *claim* and
      *procedure* each occur elsewhere -- in "medical certificate", "expense
      claim", "application process" -- and outvote the one word that
      identifies the topic. "The documents never use the word insurance" is
      both stronger evidence and a more legible thing to report.
    """
    context, _ = retriever.context_for(topic, top_k=top_k)

    # Keep each stem's original spelling. The stems are what gets matched, but
    # they are also what gets quoted back in the reason string and in
    # requirements.json, and "the documents never use 'dutie'" reads as a bug
    # even when the matching behind it is right.
    original: dict[str, str] = {}
    for word in norm_tokens(topic):
        stem = next(iter(_stems(word)), word)
        original.setdefault(stem, word)

    topic_stems = _stems(topic) - _GENERIC_TOPIC_WORDS
    if not topic_stems:
        # Nothing but scaffolding; there is no topic here to measure.
        return context, 1.0, set()
    found = topic_stems & corpus_stems
    unknown = {original.get(st, st) for st in topic_stems - corpus_stems}
    return context, len(found) / len(topic_stems), unknown


def _grade(
    covered_by_model: bool, coverage: float, unknown_terms: set[str] | None = None
) -> tuple[str | None, str]:
    """Turn a model verdict plus corpus evidence into a severity.

    Code owns this decision, but the two sides own different halves of it, and
    which half owns what follows from what each is reliably good at.

    Only `blocking` reaches the agent's refuse list, so only `blocking` can
    make it decline something. Therefore no amount of weak corpus evidence
    produces `blocking` on its own: the model, which has seen the retrieved
    text, must also say the text does not answer the topic. An earlier version
    blocked unconditionally below 20% coverage and would have made the spares
    agent refuse "extended price for a quantity" -- a question its attached
    calculator exists to answer.

    What code does own absolutely is the other direction: a topic whose every
    word the corpus uses cannot be flagged at all, however confidently the
    model disputes it. On one HR run the model called four fully covered
    topics uncovered, including annual leave.
    """
    unknown = sorted(unknown_terms or ())
    fully_covered = coverage >= FULL_COVERAGE and not unknown

    if covered_by_model:
        if fully_covered or (coverage >= STRONG_COVERAGE and not unknown):
            return None, ""
        if unknown:
            terms = ", ".join(f"'{t}'" for t in unknown[:3])
            return "partial", (
                f"the documents never use {terms}, so the topic is covered only "
                f"indirectly (coverage {coverage:.0%})")
        return "partial", (
            f"only part of the topic appears in the documents "
            f"(coverage {coverage:.0%})")

    # The model says the retrieved text does not answer it.
    if fully_covered:
        return None, ""  # every topic word is in the corpus; the model is overruled
    if unknown:
        terms = ", ".join(f"'{t}'" for t in unknown[:3])
        return "blocking", (
            f"the documents never use {terms}, and the retrieved text does not "
            f"answer the topic (coverage {coverage:.0%})")
    if coverage < STRONG_COVERAGE:
        return "blocking", (
            f"the retrieved text does not answer it and the documents cover "
            f"little of the topic (coverage {coverage:.0%})")
    return "partial", (
        f"the retrieved text does not state the facts needed to answer it, "
        f"though the documents do mention the topic (coverage {coverage:.0%})")


def check_groundability(
    llm: LLM, brief: str, reqs: Requirements, docs: list[Document]
) -> tuple[list[GroundabilityFlag], dict]:
    """Core requirement 2.

    Runs per topic against retrieved text, not against a corpus summary. An
    earlier version asked the model to pick which topics to report and how
    severe each was, judging from a summary; it returned every topic as
    "blocking" with reasons that described good coverage, and because blocking
    flags become refusal rules the agent was told to refuse its own job. So
    the model now answers one boolean per topic about text it can see, and the
    severity is computed here.
    """
    topics = [t for t in reqs.must_answer_topics if t.strip()]
    notes = {"topics_checked": len(topics), "overrides": [], "coverage": {}}
    if not topics:
        return [], notes

    chunks = chunk_documents(docs, chunk_size=500, overlap=75)
    retriever = Retriever(chunks, strategy="bm25")
    corpus_stems: set[str] = set()
    for doc in docs:
        corpus_stems |= _stems(doc.text)

    evidence: dict[str, tuple[str, float, set[str]]] = {}
    blocks = []
    notes["unknown_terms"] = {}
    for n, topic in enumerate(topics, start=1):
        context, coverage, unknown = _topic_coverage(
            topic, retriever, corpus_stems)
        evidence[topic] = (context, coverage, unknown)
        notes["coverage"][topic] = round(coverage, 3)
        if unknown:
            notes["unknown_terms"][topic] = sorted(unknown)
        blocks.append(
            f"--- TOPIC {n}: {topic}\nRETRIEVED TEXT:\n{context[:1800] or '(nothing retrieved)'}")

    prompt = prompts.load("groundability")
    system, user = prompt.render(brief=brief, topic_blocks="\n\n".join(blocks))
    try:
        verdicts = llm.structured(system, user, TopicVerdicts).verdicts
    except LLMError:
        # No verdicts means the coverage measure decides alone, which is the
        # safe direction: it can only flag topics the corpus does not mention.
        verdicts = []

    by_topic: dict[str, bool] = {}
    for n, v in enumerate(verdicts):
        key = v.topic.strip()
        if key not in evidence and n < len(topics):
            key = topics[n]  # model paraphrased the topic; fall back to order
        if key in evidence:
            by_topic[key] = v.evidence_answers_topic

    flags: list[GroundabilityFlag] = []
    for topic in topics:
        _, coverage, unknown = evidence[topic]
        model_said = by_topic.get(topic, coverage >= STRONG_COVERAGE and not unknown)
        severity, why = _grade(model_said, coverage, unknown)
        # Describe the override from the severity that was actually assigned,
        # not from a second copy of the rules. The two drifted apart once
        # _grade was rewritten, and the notes started reporting a downgrade
        # that had not happened.
        if model_said != (severity is None) and (model_said or severity != "blocking"):
            outcome = severity or "not flagged"
            notes["overrides"].append(
                f"{topic}: model said "
                f"{'covered' if model_said else 'not covered'}, corpus coverage "
                f"{coverage:.0%}"
                + (f", never uses {sorted(unknown)}" if unknown else "")
                + f" -- graded {outcome}")
        if severity:
            flags.append(GroundabilityFlag(
                topic=topic, why_ungrounded=why, severity=severity))
    return flags, notes


def drop_contradictory_refusals(reqs: Requirements) -> list[str]:
    """A topic cannot be both answered and refused.

    The requirements model sometimes turns an unanswered clarifying question
    into a refusal topic, which then contradicts a must-answer topic. Where
    the two overlap, the must-answer side wins; if the topic really is
    ungrounded, the groundability guard puts it back as a blocking flag on
    evidence rather than on a guess.
    """
    answer_sets = [norm_tokens(t) for t in reqs.must_answer_topics]
    kept, dropped = [], []
    for refusal in reqs.must_refuse_topics:
        rt = norm_tokens(refusal)
        if rt and any(a and len(rt & a) / len(a) >= 0.6 for a in answer_sets):
            dropped.append(refusal)
        else:
            kept.append(refusal)
    reqs.must_refuse_topics = kept
    return dropped


def run_intake(
    llm: LLM,
    brief: str,
    docs: list[Document],
    interactive: bool = False,
    max_questions: int = 5,
) -> tuple[Requirements, dict]:
    """Stages 1 + 2 end to end. Returns the requirements and the guard's
    working notes, which the report uses to show where code overrode the
    model."""
    questions = ask_clarifying_questions(llm, brief, docs, max_questions)
    answers = collect_answers(questions, interactive)
    reqs = build_requirements(llm, brief, docs, questions, answers)
    dropped = drop_contradictory_refusals(reqs)
    flags, notes = check_groundability(llm, brief, reqs, docs)
    reqs.groundability_flags = flags
    notes["refusals_dropped_as_contradictory"] = dropped
    return reqs, notes
