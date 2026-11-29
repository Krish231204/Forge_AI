"""The factory: runs all nine stages and commits every artifact.

Ordering is not arbitrary. Intake and the groundability guard run before
generation so that an un-supportable topic becomes a refusal rule instead of
a hallucination. The eval set is generated from the documents *before* the
agent is first scored, so the exam is not written with knowledge of the
answers the agent happens to give. The optimiser runs last, against a frozen
eval set -- regenerating the tests between iterations would let the factory
improve its score by making the exam easier, which is the most obvious way a
system like this can lie to its owner.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from forge import prompts
from forge.docs import load_folder
from forge.evalgen import generate_eval_set
from forge.generator import generate_agent
from forge.intake import run_intake
from forge.judge import run_eval
from forge.llm import LLM, Budget, BudgetExceeded
from forge.optimizer import optimize
from forge.report import build_report
from forge.runner import AgentRuntime
from forge.schemas import RunArtifacts


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def build(
    brief: str,
    doc_folder: str | Path,
    out_dir: str | Path,
    model: str = "qwen2.5:7b",
    interactive: bool = False,
    max_iterations: int = 3,
    max_tokens: int | None = None,
    max_seconds: float | None = None,
    verbose: bool = True,
) -> RunArtifacts:
    started = time.monotonic()
    doc_folder = Path(doc_folder)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    budget = Budget(max_tokens=max_tokens, max_seconds=max_seconds)
    llm = LLM(model=model, budget=budget)

    def say(msg: str) -> None:
        if verbose:
            print(f"  {msg}", flush=True)

    if not llm.available():
        raise RuntimeError(
            "Ollama is not reachable at localhost:11434. Start it with "
            "`brew services start ollama`."
        )

    # -- 1-2: intake + groundability -------------------------------------
    say("[1/6] loading documents")
    docs = load_folder(doc_folder)
    say(f"      {len(docs)} document(s), {sum(d.words for d in docs):,} words")

    say("[2/6] intake interview + groundability guard")
    reqs, intake_notes = run_intake(llm, brief, docs, interactive=interactive)
    say(f"      {len(reqs.must_answer_topics)} topics, "
        f"{len(reqs.groundability_flags)} groundability flag(s)")
    for override in intake_notes.get("overrides", []):
        say(f"      override: {override}")
    for dropped in intake_notes.get("refusals_dropped_as_contradictory", []):
        say(f"      dropped contradictory refusal: {dropped}")
    _write(out / "requirements.json", reqs.model_dump_json(indent=2))
    _write(out / "intake_notes.json", json.dumps(intake_notes, indent=2))

    # -- 3: generate the agent -------------------------------------------
    say("[3/6] generating agent definition")
    definition, notes = generate_agent(llm, brief, reqs, docs, doc_folder=doc_folder)
    say(f"      tools: {definition.tools or 'none'} | "
        f"retrieval: {definition.retrieval.strategy} top_k={definition.retrieval.top_k}")
    if notes["tools_dropped_by_validator"]:
        say(f"      validator dropped: {notes['tools_dropped_by_validator']}")
    _write(out / "agent_definition_v1.json", definition.model_dump_json(indent=2))
    _write(out / "generation_notes.json", json.dumps(notes, indent=2))

    # -- 4: generate the eval set ----------------------------------------
    say("[4/6] generating evaluation set from the documents")
    eval_set = generate_eval_set(llm, reqs, docs)
    kinds = {}
    for c in eval_set.cases:
        kinds[c.kind.value] = kinds.get(c.kind.value, 0) + 1
    say(f"      {len(eval_set.cases)} cases {kinds}")
    _write(out / "eval_set.json", eval_set.model_dump_json(indent=2))

    # -- 5-6: evaluate, then critic-optimizer loop ------------------------
    say("[5/6] baseline evaluation")
    baseline_runtime = AgentRuntime(definition, docs, llm, doc_folder=doc_folder)
    baseline_sc, baseline_results = run_eval(llm, baseline_runtime, eval_set, iteration=0)
    say(f"      baseline {baseline_sc.passed}/{baseline_sc.total} "
        f"({baseline_sc.score:.0%})")

    say(f"[6/6] critic-optimizer loop (max {max_iterations})")
    stopped_early = None
    try:
        final_def, logs, final_sc, results = optimize(
            llm, definition, docs, eval_set,
            doc_folder=doc_folder, max_iterations=max_iterations,
            baseline=(baseline_sc, baseline_results),
        )
    except BudgetExceeded as exc:
        stopped_early = str(exc)
        final_def, logs, final_sc, results = (
            definition, [], baseline_sc, baseline_results
        )
    for log in logs:
        after = f"{log.scorecard_after.score:.0%}" if log.scorecard_after else "—"
        say(f"      iter {log.iteration}: {log.scorecard_before.score:.0%} -> {after}"
            f"{'  (' + log.stopped_reason + ')' if log.stopped_reason else ''}")

    # -- 7: artifacts + honest report -------------------------------------
    artifacts = RunArtifacts(
        brief=brief,
        requirements=reqs,
        initial_definition=definition,
        final_definition=final_def,
        eval_set=eval_set,
        iterations=logs,
        final_scorecard=final_sc,
        model=model,
        elapsed_seconds=time.monotonic() - started,
    )
    artifacts.report_markdown = build_report(artifacts, results, eval_set)
    if stopped_early:
        artifacts.report_markdown += f"\n> Run stopped early: {stopped_early}\n"

    _write(out / "agent_definition.json", final_def.model_dump_json(indent=2))
    _write(out / "scorecard.json", final_sc.model_dump_json(indent=2))
    _write(out / "iterations.json",
           json.dumps([log.model_dump(mode="json") for log in logs], indent=2))
    _write(out / "results.json",
           json.dumps([r.model_dump(mode="json") for r in results], indent=2))
    _write(out / "REPORT.md", artifacts.report_markdown)
    _write(out / "usage.json", json.dumps(budget.usage.as_dict(), indent=2))
    _write(out / "brief.txt", brief.strip() + "\n")

    say(f"      final {final_sc.passed}/{final_sc.total} ({final_sc.score:.0%})")
    say(f"      artifacts -> {out}")
    llm.close()
    return artifacts
