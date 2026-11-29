"""Core requirement 8: the generic runner that executes any agent definition.

This is both the shipped product (a CLI chat against a produced agent) and the
engine the evaluation loop drives. Deliberately the same code path: if evals
ran against a different execution path from the one the user gets, the
scorecard would be measuring something nobody ships.

The runner knows nothing about HR policies or ship spares. It takes a
definition, a document folder, and a question.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, Field

from forge import prompts
from forge.docs import Document, chunk_documents, load_folder
from forge.llm import LLM, LLMError
from forge.retrieval import Retriever
from forge.schemas import AgentDefinition
from forge.tools.registry import build_registry


MAX_TOOL_CALLS = 3


class _ToolCall(BaseModel):
    tool: str = ""
    arguments: dict[str, str] = Field(default_factory=dict)


class _ToolPlan(BaseModel):
    """Which tools to call for one question. An empty list is the common case."""
    calls: list[_ToolCall] = Field(default_factory=list)


@dataclass
class Answer:
    text: str
    sources: list[str]
    context: str
    tools_used: list[str]
    tool_results: list[str] = field(default_factory=list)


class AgentRuntime:
    """A loaded, runnable agent."""

    def __init__(
        self,
        definition: AgentDefinition,
        docs: list[Document],
        llm: LLM,
        doc_folder: Path | None = None,
    ):
        self.definition = definition
        self.docs = docs
        self.llm = llm
        self.registry = build_registry(doc_folder)

        chunks = chunk_documents(
            docs,
            chunk_size=definition.retrieval.chunk_size,
            overlap=definition.retrieval.chunk_overlap,
        )
        self.retriever = Retriever(chunks, strategy=definition.retrieval.strategy)

    @classmethod
    def from_files(
        cls, definition_path: str | Path, doc_folder: str | Path, llm: LLM
    ) -> "AgentRuntime":
        definition = AgentDefinition.model_validate_json(
            Path(definition_path).read_text(encoding="utf-8")
        )
        docs = load_folder(doc_folder)
        return cls(definition, docs, llm, doc_folder=Path(doc_folder))

    # -- tools -------------------------------------------------------------

    def _coerce(self, tool, arguments: dict) -> dict:
        """Keep only declared arguments and coerce them to declared types.

        The model hands back every value as a string. Anything it invented
        that the tool does not declare is dropped rather than passed through,
        so a bad plan cannot reach the tool as an unexpected keyword.
        """
        clean = {}
        for key, declared in tool.args_schema.items():
            if key not in arguments:
                continue
            raw = str(arguments[key]).strip()
            if not raw:
                continue
            try:
                if "int" in declared:
                    clean[key] = int(float(raw))
                elif "float" in declared:
                    clean[key] = float(raw)
                else:
                    clean[key] = raw
            except ValueError:
                continue  # undeclarable value; omit and let the tool default
        return clean

    def _plan_tool_calls(self, question: str) -> list[tuple[str, dict]]:
        """Ask once which attached tools this question needs."""
        candidates = {
            name: self.registry[name]
            for name in self.definition.tools
            if name in self.registry and self.registry[name].args_schema
        }
        if not candidates:
            return []

        spec = "\n".join(
            f"- {name}: {t.description}\n  arguments: {t.args_schema}"
            for name, t in candidates.items()
        )
        system, user = prompts.load("tool_call").render(question=question, tools=spec)
        try:
            plan = self.llm.structured(system, user, _ToolPlan, temperature=0.0)
        except LLMError:
            return []  # no plan is a valid outcome; the agent answers from context

        planned: list[tuple[str, dict]] = []
        for call in plan.calls[:MAX_TOOL_CALLS]:
            tool = candidates.get(call.tool.strip())
            if tool is None:
                continue  # not attached, or invented
            planned.append((call.tool.strip(), self._coerce(tool, call.arguments)))
        return planned

    def _tool_block(self, question: str) -> tuple[str, list[str], list[str]]:
        """Run the zero-argument tools plus whatever this question planned.

        Zero-argument tools are fetched unconditionally because they are free
        and context-free -- today's date cannot be wrong for a given question.
        Everything else needs the question, so it goes through the planner.
        """
        lines: list[str] = []
        used: list[str] = []

        for name in self.definition.tools:
            tool = self.registry.get(name)
            if tool is None or tool.args_schema:
                continue
            try:
                lines.append(f"{name}: {tool.fn()}")
                used.append(name)
            except Exception as exc:
                lines.append(f"{name}: unavailable ({exc})")

        for name, args in self._plan_tool_calls(question):
            tool = self.registry[name]
            shown = ", ".join(f"{k}={v!r}" for k, v in args.items()) or "no arguments"
            try:
                result = tool.fn(**args)
            except TypeError as exc:
                # Required argument the model did not supply. Recorded rather
                # than raised: a missing tool result is a worse answer, not a
                # crashed run.
                result = f"not called ({exc})"
            except Exception as exc:
                result = f"error ({exc.__class__.__name__}: {exc})"
            else:
                used.append(name)
            lines.append(f"{name}({shown}) -> {result}")

        return "\n".join(lines), used, lines

    # -- answering ---------------------------------------------------------

    def answer(self, question: str) -> Answer:
        context, sources = self.retriever.context_for(
            question, top_k=self.definition.retrieval.top_k
        )
        tool_text, tools_used, tool_results = self._tool_block(question)
        contract = self.definition.output_contract

        parts = [f"RETRIEVED CONTEXT:\n{context}"]
        if tool_text:
            parts.append(f"TOOL RESULTS:\n{tool_text}")
        parts.append(f"QUESTION: {question}")
        parts.append(
            "Answer using only the context above. "
            f"If it does not contain the answer, reply exactly: {contract.refusal_message} "
            f"Keep the answer under {contract.max_words} words."
            + (" Cite the source filename(s) you used." if contract.must_cite_sources else "")
        )

        if tool_text:
            parts.append(
                "A tool result above is authoritative for the values it returns; "
                "prefer it over any figure you would compute yourself. But if a "
                "tool reports an error or finds nothing, that is a failure of the "
                "tool, not evidence the information is absent -- fall back to the "
                "retrieved context and never tell the user something does not "
                "exist because a tool call came back empty."
            )

        text = self.llm.text(self.definition.system_prompt, "\n\n".join(parts))
        return Answer(
            text=text,
            sources=sources,
            context=context,
            tools_used=tools_used,
            tool_results=tool_results,
        )


def chat_loop(runtime: AgentRuntime) -> None:  # pragma: no cover - interactive
    d = runtime.definition
    print(f"\n{d.name}")
    print(f"tools: {d.tools or 'none'} | retrieval: {d.retrieval.strategy} "
          f"top_k={d.retrieval.top_k} | docs: {len(runtime.docs)}")
    if runtime.retriever.degraded_reason:
        print(f"note: {runtime.retriever.degraded_reason}")
    print("Type 'exit' to quit.\n")

    while True:
        try:
            q = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if q.lower() in {"exit", "quit"}:
            return
        if not q:
            continue
        a = runtime.answer(q)
        print(f"\n{d.name} > {a.text}\n   [sources searched: {', '.join(a.sources) or 'none'}]\n")
