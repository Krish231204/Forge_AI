"""The calculator evaluates model-produced strings, so it is an injection
surface. These tests exist to keep it an AST walker rather than `eval()`."""
from pathlib import Path

import pytest

from forge.tools.registry import build_registry, validate_selection

SPARES = Path(__file__).resolve().parent.parent / "demos/spares/documents"
HR = Path(__file__).resolve().parent.parent / "demos/hr/documents"


@pytest.fixture
def reg():
    return build_registry(SPARES)


def test_calculator_arithmetic(reg):
    assert reg["calculator"].fn(expression="412.50 * 12") == "4950"
    assert reg["calculator"].fn(expression="1200 * 0.18") == "216"


@pytest.mark.parametrize("expr", [
    "__import__('os').system('echo pwned')",
    "open('/etc/passwd').read()",
    "(lambda: 1)()",
    "[].__class__.__mro__",
])
def test_calculator_rejects_non_arithmetic(reg, expr):
    """Anything that is not a literal arithmetic tree must be refused, not run."""
    out = reg["calculator"].fn(expression=expr)
    assert "error" in out.lower(), f"{expr!r} was not refused: {out!r}"


def test_csv_lookup_finds_and_misses(reg):
    hit = reg["csv_lookup"].fn(query="RX-240")
    assert "Fuel injector nozzle" in hit and "412.5" in hit
    miss = reg["csv_lookup"].fn(query="ZZ-999")
    assert "no rows" in miss.lower()


def test_validator_drops_csv_tool_on_prose_corpus():
    """A corpus with no CSV cannot support csv_lookup, whatever the model says."""
    kept, dropped = validate_selection(
        ["csv_lookup", "calculator", "invented_tool"], build_registry(HR), HR)
    assert kept == ["calculator"]
    assert any("csv_lookup" in d for d in dropped)
    assert any("invented_tool" in d for d in dropped)


def test_validator_keeps_csv_tool_when_csv_present():
    kept, _ = validate_selection(["csv_lookup"], build_registry(SPARES), SPARES)
    assert kept == ["csv_lookup"]


def test_every_tool_declares_when_not_to_use(reg):
    """A small model given only positive descriptions attaches everything."""
    for name, tool in reg.items():
        assert tool.when_not_to_use.strip(), f"{name} has no when_not_to_use"
