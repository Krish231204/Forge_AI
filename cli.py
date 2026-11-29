#!/usr/bin/env python3
"""ForgeAI command line.

    python cli.py build --brief-file demos/hr/brief.txt --docs demos/hr/documents --out runs/hr
    python cli.py build --brief "..." --docs path/to/folder --out runs/unseen --interactive
    python cli.py chat  --definition runs/hr/agent_definition.json --docs demos/hr/documents

`build` is what runs at the review, so it must work unattended: no prompts,
no blocking input, and a non-zero exit code if it could not produce an agent.
`--interactive` opts into the clarifying dialogue.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from forge.factory import build
from forge.llm import LLM
from forge.runner import AgentRuntime, chat_loop


def _resolve_brief(args) -> str:
    if args.brief_file:
        return Path(args.brief_file).read_text(encoding="utf-8").strip()
    if args.brief:
        return args.brief.strip()
    raise SystemExit("provide --brief or --brief-file")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="forge", description="ForgeAI — the agent that builds agents")
    sub = parser.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build", help="run the factory end to end")
    b.add_argument("--brief", help="one-paragraph brief")
    b.add_argument("--brief-file", help="file containing the brief")
    b.add_argument("--docs", required=True, help="document folder")
    b.add_argument("--out", required=True, help="where to write artifacts")
    b.add_argument("--model", default="qwen2.5:7b")
    b.add_argument("--interactive", action="store_true",
                   help="ask the clarifying questions at the terminal")
    b.add_argument("--max-iterations", type=int, default=3)
    b.add_argument("--max-tokens", type=int, default=None, help="token budget for the run")
    b.add_argument("--max-seconds", type=float, default=None, help="wall-clock budget")

    c = sub.add_parser("chat", help="chat with a produced agent")
    c.add_argument("--definition", required=True)
    c.add_argument("--docs", required=True)
    c.add_argument("--model", default="qwen2.5:7b")

    args = parser.parse_args(argv)

    if args.command == "build":
        try:
            artifacts = build(
                brief=_resolve_brief(args),
                doc_folder=args.docs,
                out_dir=args.out,
                model=args.model,
                interactive=args.interactive,
                max_iterations=args.max_iterations,
                max_tokens=args.max_tokens,
                max_seconds=args.max_seconds,
            )
        except Exception as exc:
            print(f"\nforge: build failed: {exc.__class__.__name__}: {exc}", file=sys.stderr)
            return 1
        sc = artifacts.final_scorecard
        print(f"\nBuilt '{artifacts.final_definition.name}' — "
              f"{sc.passed}/{sc.total} ({sc.score:.0%}). See {args.out}/REPORT.md")
        return 0

    if args.command == "chat":
        llm = LLM(model=args.model)
        if not llm.available():
            print("forge: Ollama is not running (brew services start ollama)", file=sys.stderr)
            return 1
        chat_loop(AgentRuntime.from_files(args.definition, args.docs, llm))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
