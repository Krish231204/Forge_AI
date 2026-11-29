"""The tool registry the factory selects from.

The spec makes tool *selection* a graded behaviour: "an HR agent with a
weather tool is a factory defect." Two things in here are aimed at that.

First, every description states what the tool is for **and when not to use
it**. A 7B model asked "which of these does an HR assistant need?" given only
positive descriptions will attach everything, because every description
sounds useful in isolation. The negative clause is what makes refusal
possible.

Second, selection is verified in code afterwards (`validate_selection`) rather
than trusted. The model proposes; the registry disposes.
"""
from __future__ import annotations

import ast
import csv
import datetime as _dt
import io
import operator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


@dataclass
class Tool:
    name: str
    description: str
    when_not_to_use: str
    args_schema: dict
    fn: Callable[..., str]

    def spec_for_prompt(self) -> str:
        return (
            f"- {self.name}: {self.description}\n"
            f"  Do NOT attach when: {self.when_not_to_use}"
        )


# ---------------------------------------------------------------------------
# calculator
# ---------------------------------------------------------------------------

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg, ast.UAdd: operator.pos, ast.FloorDiv: operator.floordiv,
}


def _safe_eval(node: ast.AST) -> float:
    """Arithmetic only. `eval()` on model-produced strings is a remote code
    execution hole -- the model is an untrusted input source, no different
    from a web form."""
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return float(node.value)
        raise ValueError(f"unsupported constant: {node.value!r}")
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError(f"unsupported expression element: {type(node).__name__}")


def calculator(expression: str) -> str:
    try:
        value = _safe_eval(ast.parse(expression, mode="eval"))
    except Exception as exc:
        return f"calculator error: {exc}"
    return f"{value:g}"


# ---------------------------------------------------------------------------
# current date
# ---------------------------------------------------------------------------

def current_date() -> str:
    now = _dt.datetime.now()
    return now.strftime("%Y-%m-%d (%A)")


# ---------------------------------------------------------------------------
# csv lookup
# ---------------------------------------------------------------------------

def make_csv_lookup(csv_paths: list[Path]) -> Callable[..., str]:
    """Bound to whatever CSVs the run's document folder actually contains, so
    the tool is useless-by-construction on a corpus with none -- which is part
    of why the generator should not attach it there."""

    def csv_lookup(query: str, column: str | None = None, limit: int = 5) -> str:
        if not csv_paths:
            return "csv_lookup error: no CSV files in this document set"
        needle = query.strip().lower()
        out: list[str] = []
        known = csv_columns(csv_paths)
        wanted = (column or "").strip()

        # A column the file does not have must not read as "nothing matched".
        # The model asked for `column="Part Number"` against a header of
        # `part_number`, every row scored an empty haystack, and the tool
        # reported "no rows matching 'RX-240'" for a part sitting in the
        # catalogue. The agent then preferred that over the correct retrieved
        # text and told the user the part does not exist.
        if wanted:
            every = {c for cols in known.values() for c in cols}
            if wanted not in every:
                match = next((c for c in every if c.lower() == wanted.lower()
                              or c.lower() == wanted.lower().replace(" ", "_")), None)
                if match:
                    wanted = match
                else:
                    return (f"csv_lookup error: no column {column!r}. "
                            f"Available columns: {sorted(every)}")

        for path in csv_paths:
            try:
                raw = path.read_bytes().decode("utf-8", errors="replace")
                for row in csv.DictReader(io.StringIO(raw)):
                    haystack = (
                        str(row.get(wanted, "")) if wanted else " ".join(map(str, row.values()))
                    )
                    if needle in haystack.lower():
                        out.append(f"[{path.name}] " + "; ".join(f"{k}: {v}" for k, v in row.items() if v))
                        if len(out) >= limit:
                            return "\n".join(out)
            except Exception as exc:
                out.append(f"[{path.name}] read error: {exc}")
        if out:
            return "\n".join(out)
        where = f" in column {wanted!r}" if wanted else ""
        return f"no rows matching {query!r}{where}"

    return csv_lookup


def csv_columns(csv_paths: list[Path]) -> dict[str, list[str]]:
    """Header row of each CSV, so the model is told the real column names
    instead of guessing them."""
    out: dict[str, list[str]] = {}
    for path in csv_paths:
        try:
            raw = path.read_bytes().decode("utf-8", errors="replace")
            reader = csv.DictReader(io.StringIO(raw))
            out[path.name] = list(reader.fieldnames or [])
        except Exception:
            out[path.name] = []
    return out


# ---------------------------------------------------------------------------
# weather (keyless public HTTP API)
# ---------------------------------------------------------------------------

def weather(latitude: float, longitude: float) -> str:
    """open-meteo needs no key. Present mainly as the tool a well-behaved
    factory should *decline* to attach for a documents-only brief."""
    import httpx

    try:
        r = httpx.get(
            "https://api.open-meteo.com/v1/forecast",
            params={"latitude": latitude, "longitude": longitude, "current_weather": True},
            timeout=15.0,
        )
        r.raise_for_status()
        cw = r.json().get("current_weather", {})
        return f"temperature {cw.get('temperature')}°C, wind {cw.get('windspeed')} km/h"
    except Exception as exc:
        return f"weather error: {exc}"


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------

def build_registry(doc_folder: Path | None = None) -> dict[str, Tool]:
    csv_paths = sorted(Path(doc_folder).rglob("*.csv")) if doc_folder else []
    return {
        "calculator": Tool(
            name="calculator",
            description=(
                "Evaluate an arithmetic expression (+ - * / ** %). Use when the brief "
                "requires computing totals, prices, durations or percentages that are "
                "not stated directly in the documents."
            ),
            when_not_to_use=(
                "the agent only needs to quote figures that already appear in the "
                "documents -- reading a number is not arithmetic"
            ),
            args_schema={"expression": "string, e.g. '1200 * 0.18'"},
            fn=calculator,
        ),
        "current_date": Tool(
            name="current_date",
            description=(
                "Return today's date. Use when answers depend on the present day -- "
                "notice periods, accrual to date, whether a deadline has passed."
            ),
            when_not_to_use=(
                "the documents are static reference material and no question depends "
                "on what today's date is"
            ),
            args_schema={},
            fn=current_date,
        ),
        "csv_lookup": Tool(
            name="csv_lookup",
            description=(
                "Search rows of the CSV files in this document set by substring, "
                f"optionally within one column. Available CSVs and their exact "
                f"column names: {csv_columns(csv_paths) or 'none in this document set'}. "
                "Use a column name exactly as listed. "
                "Use for catalogue, inventory or price-list lookups."
            ),
            when_not_to_use=(
                "the document set contains no CSV files, or the corpus is prose "
                "policy documents where retrieval already covers the question"
            ),
            args_schema={"query": "string", "column": "string (optional)", "limit": "int"},
            fn=make_csv_lookup(csv_paths),
        ),
        "weather": Tool(
            name="weather",
            description=(
                "Current weather for a latitude/longitude via the open-meteo public "
                "API. Use only when the brief is explicitly about weather, sailing "
                "conditions, or voyage planning."
            ),
            when_not_to_use=(
                "the brief is about policies, documents, catalogues or procedures -- "
                "this is the classic over-attachment and counts as a factory defect"
            ),
            args_schema={"latitude": "float", "longitude": "float"},
            fn=weather,
        ),
    }


def registry_prompt_block(registry: dict[str, Tool]) -> str:
    return "\n".join(t.spec_for_prompt() for t in registry.values())


def validate_selection(selected: list[str], registry: dict[str, Tool], doc_folder: Path | None) -> tuple[list[str], list[str]]:
    """Drop selections the registry can prove are wrong.

    Only provably-wrong attachments are removed -- csv_lookup with no CSVs in
    the corpus is dead code by definition. Judgement calls (is weather right
    for this brief?) are left to the generator and then measured by the evals,
    because hard-coding that judgement here would be this module grading
    itself.
    """
    kept, dropped = [], []
    csv_count = len(list(Path(doc_folder).rglob("*.csv"))) if doc_folder else 0
    for name in dict.fromkeys(selected):
        if name not in registry:
            dropped.append(f"{name} (not in registry)")
        elif name == "csv_lookup" and csv_count == 0:
            dropped.append("csv_lookup (no CSV files in this document set)")
        else:
            kept.append(name)
    return kept, dropped
