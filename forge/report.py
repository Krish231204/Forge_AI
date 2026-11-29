"""Core requirement 7: the honest report.

"A factory that claims 100% is suspicious; a factory that explains its 78% is
hired." So this module is written to make the failures the most prominent
thing in the document, and to state the limits of its own evidence.

Specifically it always reports: what still fails and why, which fixes did not
pay for themselves, where the judge was overridden by deterministic checks,
and the ways this score could be wrong. That last section is not modesty --
the eval set is model-generated, so the score is measured against an exam the
factory wrote itself, and a reader needs to know that to weigh the number.
"""
from __future__ import annotations

from forge.schemas import (
    CaseResult,
    EvalSet,
    FailureCategory,
    IterationLog,
    RunArtifacts,
)

_CATEGORY_EXPLANATION = {
    FailureCategory.RETRIEVAL_MISS:
        "the answer exists in the documents but was not in the retrieved context",
    FailureCategory.PROMPT_DEFECT:
        "the context was right but the agent did not use it correctly",
    FailureCategory.HALLUCINATION:
        "the agent asserted something the context does not support",
    FailureCategory.WRONG_REFUSAL:
        "the agent refused something answerable, or answered something it should have refused",
}


def _pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def build_report(artifacts: RunArtifacts, results: list[CaseResult], eval_set: EvalSet) -> str:
    sc = artifacts.final_scorecard
    failures = [r for r in results if not r.passed]
    lines: list[str] = []

    lines.append(f"# {artifacts.final_definition.name} — build report\n")
    lines.append(
        f"**Final score: {sc.passed}/{sc.total} ({_pct(sc.score)})** · "
        f"model `{artifacts.model}` · {artifacts.elapsed_seconds:.0f}s · "
        f"{len(artifacts.iterations)} optimisation iteration(s)\n"
    )
    lines.append(f"> Brief: {artifacts.brief.strip()}\n")

    # -- what still fails, first. This is the section that matters.
    lines.append("## What still fails\n")
    if not failures:
        lines.append(
            "No case in the generated set fails. **Treat this with suspicion rather "
            "than satisfaction:** the eval set was written by the same model family "
            "that answers it, so a perfect score is at least as likely to mean the "
            "exam is too easy as it is to mean the agent is correct. The unseen-brief "
            "run at review is the real measurement.\n"
        )
    else:
        by_cat: dict[FailureCategory, list[CaseResult]] = {}
        for r in failures:
            by_cat.setdefault(r.failure_category, []).append(r)
        for cat, items in sorted(by_cat.items(), key=lambda kv: -len(kv[1])):
            lines.append(
                f"### {cat.value} — {len(items)} case(s)\n\n"
                f"*{_CATEGORY_EXPLANATION.get(cat, '')}*\n"
            )
            for r in items[:5]:
                lines.append(
                    f"- **{r.case_id}**: {r.question}\n"
                    f"  - agent said: {r.answer[:200].strip()}\n"
                    f"  - retrieved: {', '.join(r.retrieved_sources) or 'nothing'}"
                    f" · fact recall {r.fact_recall:.0%}\n"
                    f"  - judge: {r.judge_reasoning[:160]}\n"
                )
            if len(items) > 5:
                lines.append(f"  _…and {len(items) - 5} more in `results.json`._\n")

    # -- per-iteration scorecard
    lines.append("## Iterations\n")
    if not artifacts.iterations:
        lines.append("No optimisation ran — the first evaluation left nothing to fix.\n")
    else:
        lines.append("| # | before | after | delta | change | outcome |")
        lines.append("|---|---|---|---|---|---|")
        for log in artifacts.iterations:
            after = _pct(log.scorecard_after.score) if log.scorecard_after else "—"
            delta = f"{log.delta:+.0%}" if log.scorecard_after else "—"
            change = "; ".join(f"`{f.target}`" for f in log.fixes) or "none"
            outcome = log.stopped_reason or "kept"
            lines.append(
                f"| {log.iteration} | {_pct(log.scorecard_before.score)} | {after} "
                f"| {delta} | {change} | {outcome} |"
            )
        lines.append("")
        for log in artifacts.iterations:
            for f in log.fixes:
                lines.append(
                    f"**Iteration {log.iteration} · `{f.target}`** — {f.rationale}\n\n"
                    f"- addresses: {', '.join(c.value for c in f.addresses_categories)} "
                    f"({len(f.addresses_case_ids)} case(s))\n"
                    f"- before: `{f.before[:160]}`\n"
                    f"- after: `{f.after[:160]}`\n"
                )

    # -- breakdown
    lines.append("## Breakdown by case type\n")
    lines.append("| kind | passed | total | rate |")
    lines.append("|---|---|---|---|")
    for kind, b in sorted(sc.by_kind.items()):
        rate = b["passed"] / b["total"] if b["total"] else 0
        lines.append(f"| {kind} | {b['passed']} | {b['total']} | {_pct(rate)} |")
    lines.append("")

    # -- the agent that was produced
    d = artifacts.final_definition
    lines.append("## The agent that was built\n")
    lines.append(
        f"- **tools attached:** {', '.join(d.tools) if d.tools else 'none'}\n"
        f"- **retrieval:** {d.retrieval.strategy}, chunk {d.retrieval.chunk_size}"
        f"/{d.retrieval.chunk_overlap}, top_k {d.retrieval.top_k}\n"
        f"- **refuses:** {', '.join(d.refuse_topics) if d.refuse_topics else 'nothing beyond un-grounded questions'}\n"
    )
    tool_cases: dict[str, int] = {}
    for res in results:
        for tool in res.tools_used:
            tool_cases[tool] = tool_cases.get(tool, 0) + 1
    if d.tools:
        lines.append("### Did the attached tools earn their place\n")
        lines.append("| tool | cases that invoked it |")
        lines.append("|---|---|")
        for tool in d.tools:
            lines.append(f"| `{tool}` | {tool_cases.get(tool, 0)} / {len(results)} |")
        unused = [t for t in d.tools if not tool_cases.get(t)]
        lines.append("")
        if unused:
            lines.append(
                f"**{', '.join('`' + t + '`' for t in unused)} was attached and never "
                f"invoked.** Over-attachment is a defect by the spec, so this is a "
                f"finding against the generated agent, not a neutral observation.\n"
            )
    elif tool_cases:
        lines.append(
            f"### Tools\n\nNo tools were attached, yet {tool_cases} were invoked. "
            f"That is a bug.\n"
        )
    else:
        lines.append(
            "### Tools\n\nNone attached, none invoked. For a corpus answered "
            "entirely by quotation that is the correct outcome: attaching a tool "
            "the brief does not need is a scored defect.\n"
        )

    if artifacts.requirements.groundability_flags:
        lines.append("### Groundability flags raised at intake\n")
        for f in artifacts.requirements.groundability_flags:
            lines.append(f"- **{f.topic}** ({f.severity}) — {f.why_ungrounded}")
        lines.append(
            "\nBlocking topics were added to the agent's refuse list, so it declines "
            "them rather than answering from the model's own priors.\n"
        )

    # -- how to distrust this number
    overridden = sum(1 for r in results if "override:" in r.judge_reasoning)
    lines.append("## How much to trust this score\n")
    lines.append(
        f"- **The eval set is model-generated** ({len(eval_set.cases)} cases from "
        f"`{eval_set.generated_by_prompt}`). The agent is being marked against an exam "
        f"written by the same small model that answers it. Shared blind spots do not "
        f"show up as failures.\n"
        f"- **Deterministic checks overrode the LLM judge on {overridden} case(s).** "
        f"Each override is a case where a fluent answer would otherwise have passed on "
        f"the judge's say-so alone.\n"
        f"- **Must-refuse cases are graded in code, not by the model** — refusal "
        f"detection is a string check, so that slice of the score carries no judge risk.\n"
        f"- **Only {len(artifacts.iterations)} iteration(s) ran** (cap 3). Remaining "
        f"failures are not evidence that they are unfixable, only that the budget ended.\n"
    )
    if artifacts.requirements.clarifying_answers and all(
        a.startswith("(unattended") for a in artifacts.requirements.clarifying_answers
    ):
        lines.append(
            "- **This was an unattended run.** Nobody answered the clarifying "
            "questions, so the requirements were inferred from the documents alone.\n"
        )

    return "\n".join(lines)
