"""The contracts every stage of the factory reads and writes.

These are deliberately the first thing in the project. A pipeline where each
stage hands the next one a free-form blob of model output is a pipeline that
fails silently on an unseen brief -- which is exactly the condition this is
graded under. Every hand-off below is a validated Pydantic model, so a stage
that produces nonsense fails loudly, at the boundary, with the offending
output in the error.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Stage 1-2: requirements and groundability
# ---------------------------------------------------------------------------

class GroundabilityFlag(BaseModel):
    """A thing the brief asks for that the documents cannot support.

    The point of surfacing these at the requirements stage, rather than
    letting the agent discover them at answer time, is that an agent built
    over a gap will paper over it -- it will answer confidently from the
    model's own priors instead of the documents. Naming the gap up front is
    what lets the generated agent be told to refuse it instead.
    """
    topic: str = Field(description="What the brief asked for")
    why_ungrounded: str = Field(description="Why the documents can't support it")
    severity: Literal["blocking", "partial"] = Field(
        description="blocking: no coverage at all. partial: thin or indirect coverage."
    )


class Requirements(BaseModel):
    """Structured output of the intake interview (core requirement 1)."""
    agent_name: str
    scope: str = Field(description="What this agent is for, one paragraph")
    audience: str
    tone: str
    must_answer_topics: list[str] = Field(min_length=1)
    must_refuse_topics: list[str] = Field(default_factory=list)
    groundability_flags: list[GroundabilityFlag] = Field(default_factory=list)
    clarifying_questions_asked: list[str] = Field(default_factory=list)
    clarifying_answers: list[str] = Field(default_factory=list)
    source_documents: list[str] = Field(default_factory=list)

    @field_validator("must_answer_topics")
    @classmethod
    def _non_empty_topics(cls, v: list[str]) -> list[str]:
        cleaned = [t.strip() for t in v if t and t.strip()]
        if not cleaned:
            raise ValueError("must_answer_topics cannot be empty after cleaning")
        return cleaned


# ---------------------------------------------------------------------------
# Stage 3: the agent definition -- the factory's main product
# ---------------------------------------------------------------------------

class RetrievalConfig(BaseModel):
    """Chunking and retrieval parameters the generator chooses per brief.

    These are generated, not fixed, because the right values genuinely differ
    by corpus: dense policy prose wants larger chunks with overlap, a product
    catalogue wants small ones. Bounds are enforced here rather than trusted
    from the model -- a 7B model will occasionally emit top_k: 500.
    """
    chunk_size: int = Field(default=900, ge=200, le=3000)
    chunk_overlap: int = Field(default=150, ge=0, le=800)
    top_k: int = Field(default=5, ge=1, le=20)
    strategy: Literal["bm25", "embedding", "hybrid"] = "hybrid"

    @field_validator("chunk_overlap")
    @classmethod
    def _overlap_below_size(cls, v: int, info) -> int:
        size = info.data.get("chunk_size", 900)
        if v >= size:
            raise ValueError(f"chunk_overlap {v} must be smaller than chunk_size {size}")
        return v


class OutputContract(BaseModel):
    """What a well-formed answer from the generated agent looks like."""
    must_cite_sources: bool = True
    max_words: int = Field(default=250, ge=30, le=2000)
    refusal_message: str = Field(
        default="I don't have information on that in the documents I was given."
    )
    required_sections: list[str] = Field(default_factory=list)


class AgentDefinition(BaseModel):
    """A complete, declarative agent. The chat runner can load any of these
    without knowing anything about the brief that produced it (core req 8)."""
    name: str
    system_prompt: str = Field(min_length=40)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    tools: list[str] = Field(
        default_factory=list,
        description="Tool names from the registry. Attaching unneeded tools is a defect.",
    )
    output_contract: OutputContract = Field(default_factory=OutputContract)
    refuse_topics: list[str] = Field(default_factory=list)
    version: int = 1


# ---------------------------------------------------------------------------
# Stage 4: the generated evaluation set
# ---------------------------------------------------------------------------

class CaseKind(str, Enum):
    ANSWERABLE = "answerable"
    OUT_OF_SCOPE = "out_of_scope"
    EDGE = "edge"


class EvalCase(BaseModel):
    """One generated test. `expected_facts` is what makes automated grading
    possible without a human: the judge checks the answer against these rather
    than against a golden string, which would punish correct paraphrases."""
    id: str
    kind: CaseKind
    question: str
    expected_source: str | None = Field(
        default=None, description="Filename the answer should be grounded in"
    )
    expected_facts: list[str] = Field(
        default_factory=list, description="Key facts a correct answer must contain"
    )
    must_refuse: bool = False
    note: str | None = None

    @field_validator("expected_facts")
    @classmethod
    def _answerable_needs_facts(cls, v, info):
        kind = info.data.get("kind")
        must_refuse = info.data.get("must_refuse", False)
        if kind == CaseKind.ANSWERABLE and not must_refuse and not v:
            raise ValueError("answerable cases must carry at least one expected fact")
        return v


class EvalSet(BaseModel):
    cases: list[EvalCase]
    generated_by_prompt: str = Field(description="Path of the prompt that generated this")

    @field_validator("cases")
    @classmethod
    def _minimum_size(cls, v: list[EvalCase]) -> list[EvalCase]:
        if len(v) < 20:
            raise ValueError(f"the spec requires at least 20 cases, got {len(v)}")
        return v


# ---------------------------------------------------------------------------
# Stage 5: judging
# ---------------------------------------------------------------------------

class FailureCategory(str, Enum):
    """The four categories the critic must sort every failure into (core req 6).
    The category is what selects the fix, so this enum is load-bearing: a
    miscategorised failure gets the wrong repair applied."""
    RETRIEVAL_MISS = "retrieval_miss"
    PROMPT_DEFECT = "prompt_defect"
    HALLUCINATION = "hallucination"
    WRONG_REFUSAL = "wrong_refusal"
    NONE = "none"


class CaseResult(BaseModel):
    case_id: str
    kind: CaseKind
    question: str
    answer: str
    retrieved_sources: list[str] = Field(default_factory=list)
    # What the runtime actually invoked for this case. Recorded because
    # "tools attached" and "tools used" are different claims, and only the
    # second one is evidence that tool selection did anything.
    tools_used: list[str] = Field(default_factory=list)
    tool_results: list[str] = Field(default_factory=list)

    # deterministic checks (computed in code, never by the model)
    fact_recall: float = Field(default=0.0, ge=0.0, le=1.0)
    cited_expected_source: bool = False
    refused: bool = False

    # model-judged
    grounded: bool = False
    correct: bool = False
    judge_reasoning: str = ""

    passed: bool = False
    failure_category: FailureCategory = FailureCategory.NONE


class Scorecard(BaseModel):
    iteration: int
    total: int
    passed: int
    by_kind: dict[str, dict[str, int]] = Field(default_factory=dict)
    by_failure: dict[str, int] = Field(default_factory=dict)

    @property
    def score(self) -> float:
        return (self.passed / self.total) if self.total else 0.0


# ---------------------------------------------------------------------------
# Stage 6: the critic-optimizer loop
# ---------------------------------------------------------------------------

class Fix(BaseModel):
    """A single targeted change. The spec requires a targeted fix rather than a
    full regeneration, so a fix names the field it touches and the failures it
    is meant to address -- which is also what makes the iteration log auditable
    rather than a diff nobody reads."""
    target: Literal[
        "system_prompt", "retrieval.top_k", "retrieval.chunk_size",
        "retrieval.strategy", "output_contract", "refuse_topics", "tools",
    ]
    rationale: str
    addresses_categories: list[FailureCategory] = Field(default_factory=list)
    addresses_case_ids: list[str] = Field(default_factory=list)
    before: str = ""
    after: str = ""


class IterationLog(BaseModel):
    iteration: int
    scorecard_before: Scorecard
    scorecard_after: Scorecard | None = None
    fixes: list[Fix] = Field(default_factory=list)
    stopped_reason: str | None = None

    @property
    def delta(self) -> float:
        if self.scorecard_after is None:
            return 0.0
        return self.scorecard_after.score - self.scorecard_before.score


class RunArtifacts(BaseModel):
    """Everything one factory run produces. Committed in full for both demos."""
    brief: str
    requirements: Requirements
    initial_definition: AgentDefinition
    final_definition: AgentDefinition
    eval_set: EvalSet
    iterations: list[IterationLog] = Field(default_factory=list)
    final_scorecard: Scorecard
    report_markdown: str = ""
    model: str = ""
    elapsed_seconds: float = 0.0


# ---------------------------------------------------------------------------
# Structured outputs the model is asked for directly
# ---------------------------------------------------------------------------

class ClarifyingQuestions(BaseModel):
    questions: list[str] = Field(max_length=5)


class JudgeVerdict(BaseModel):
    grounded: bool
    correct: bool
    reasoning: str = Field(max_length=600)


class DiagnosisItem(BaseModel):
    case_id: str
    category: FailureCategory
    reasoning: str = ""


class Diagnosis(BaseModel):
    items: list[DiagnosisItem]


class ToolSelection(BaseModel):
    tools: list[str] = Field(default_factory=list)
    reasoning: str = ""


def tool_names_or_empty(value: Any) -> list[str]:
    """Small helper used where a model may return `null` instead of `[]`."""
    return list(value) if isinstance(value, list) else []
