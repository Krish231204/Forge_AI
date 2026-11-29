"""Core requirement 3: turn requirements + documents into an agent definition.

Produces the system prompt, retrieval configuration, tool selection and output
contract. Two deliberate choices here:

- Retrieval parameters are *derived in code* from measured corpus properties,
  not asked of the model. A 7B model has no basis for choosing a chunk size and
  will return a plausible-looking round number; median paragraph length is a
  real signal. The model chooses the strategy, which is a judgement call it can
  actually make from the brief.
- Tool selection is proposed by the model and then checked by the registry.
"""
from __future__ import annotations

import statistics
from pathlib import Path

from pydantic import BaseModel, Field

from forge import prompts
from forge.docs import Document, corpus_summary
from forge.llm import LLM
from forge.schemas import (
    AgentDefinition,
    GroundabilityFlag,
    OutputContract,
    Requirements,
    RetrievalConfig,
    ToolSelection,
)
from forge.tools.registry import build_registry, registry_prompt_block, validate_selection

DEFAULT_REFUSAL = (
    "I don't have information on that in the documents I was given."
)


class GeneratedPrompt(BaseModel):
    system_prompt: str = Field(min_length=40)
    tone_note: str = ""


def derive_retrieval_config(docs: list[Document], strategy: str = "hybrid") -> RetrievalConfig:
    """Size chunks from the corpus rather than guessing.

    Long-paragraph policy prose needs chunks big enough to hold a whole clause;
    a flattened CSV is one short line per row and wants small chunks and a
    higher top_k, because the answer is one row among many rather than one
    passage.
    """
    paragraphs = [
        p.strip() for d in docs for p in d.text.split("\n\n") if len(p.strip()) > 40
    ]
    median_para = statistics.median([len(p) for p in paragraphs]) if paragraphs else 500
    row_like = sum(1 for d in docs if d.kind == "csv") / max(len(docs), 1)

    if row_like >= 0.5:
        chunk_size, overlap, top_k = 600, 80, 8
    else:
        chunk_size = int(min(max(median_para * 2, 500), 1600))
        overlap = int(chunk_size * 0.15)
        top_k = 5

    return RetrievalConfig(
        chunk_size=chunk_size, chunk_overlap=overlap, top_k=top_k, strategy=strategy
    )


def select_tools(
    llm: LLM, brief: str, reqs: Requirements, doc_folder: Path | None
) -> tuple[list[str], str, list[str]]:
    """Returns (kept tools, model reasoning, dropped-with-reason)."""
    registry = build_registry(doc_folder)
    prompt = prompts.load("tool_selection")
    system, user = prompt.render(
        brief=brief,
        requirements=reqs.model_dump_json(indent=2),
        tools=registry_prompt_block(registry),
    )
    proposal = llm.structured(system, user, ToolSelection)
    kept, dropped = validate_selection(proposal.tools, registry, doc_folder)
    return kept, proposal.reasoning, dropped


def generate_agent(
    llm: LLM,
    brief: str,
    reqs: Requirements,
    docs: list[Document],
    doc_folder: Path | None = None,
    strategy: str = "hybrid",
) -> tuple[AgentDefinition, dict]:
    """Core requirement 3. Returns the definition plus notes for the report."""
    # Blocking and partial flags mean different things and must not be handed
    # to the generator as one list. A partial flag says "thin coverage, answer
    # carefully"; passing it under a refusal instruction turns weak evidence
    # into a refusal rule, which is how the groundability bug came back a
    # second time after the guard itself was fixed.
    blocking = [f for f in reqs.groundability_flags if f.severity == "blocking"]
    partial = [f for f in reqs.groundability_flags if f.severity != "blocking"]
    flags_text = (
        "\n".join(f"- {f.topic}: {f.why_ungrounded}" for f in blocking)
        or "(none — the documents support everything the brief asks for)"
    )
    partial_text = (
        "\n".join(f"- {f.topic}: {f.why_ungrounded}" for f in partial)
        or "(none)"
    )

    prompt = prompts.load("agent_generator")
    system, user = prompt.render(
        requirements=reqs.model_dump_json(indent=2),
        flags=flags_text,
        partial_flags=partial_text,
        corpus=corpus_summary(docs, max_chars=2500),
        refusal=DEFAULT_REFUSAL,
    )
    generated = llm.structured(system, user, GeneratedPrompt)

    tools, tool_reasoning, dropped = select_tools(llm, brief, reqs, doc_folder)

    # Topics the documents cannot support are added to the refuse list
    # regardless of what the generator produced. This is the groundability
    # guard actually biting: flagging a gap and then building an agent that
    # answers it anyway would make the guard decorative.
    refuse = list(
        dict.fromkeys(
            reqs.must_refuse_topics
            + [f.topic for f in reqs.groundability_flags if f.severity == "blocking"]
        )
    )

    definition = AgentDefinition(
        name=reqs.agent_name,
        system_prompt=generated.system_prompt,
        retrieval=derive_retrieval_config(docs, strategy=strategy),
        tools=tools,
        output_contract=OutputContract(refusal_message=DEFAULT_REFUSAL),
        refuse_topics=refuse,
        version=1,
    )

    notes = {
        "tool_reasoning": tool_reasoning,
        "tools_dropped_by_validator": dropped,
        "retrieval_derived_from": {
            "documents": len(docs),
            "csv_fraction": round(
                sum(1 for d in docs if d.kind == "csv") / max(len(docs), 1), 2
            ),
        },
        "generator_prompt": prompts.load("agent_generator").path,
    }
    return definition, notes
