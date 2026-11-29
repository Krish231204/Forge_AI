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


class TestCsvColumnHandling:
    """A tool that fails silently is worse than one that errors.

    The planner asked csv_lookup for `column="Part Number"` against a header
    of `part_number`. Every row scored an empty haystack, the tool reported
    "no rows matching 'RX-240'", and the agent — told that tool results are
    authoritative — informed the user that a part sitting in the catalogue
    does not exist. Two separate defects: the model was never told the real
    column names, and an unknown column was indistinguishable from an absent
    row.
    """

    def test_model_is_told_the_real_column_names(self, reg):
        """It cannot use a column name it has never been shown."""
        desc = reg["csv_lookup"].description
        assert "part_number" in desc and "unit_price_usd" in desc

    def test_human_style_column_name_is_normalised(self, reg):
        """Regression: the exact argument the planner produced."""
        out = reg["csv_lookup"].fn(query="RX-240", column="Part Number")
        assert "Fuel injector nozzle" in out and "412.5" in out

    def test_exact_column_name_works(self, reg):
        assert "412.5" in reg["csv_lookup"].fn(query="RX-240", column="part_number")

    def test_unknown_column_errors_and_names_the_alternatives(self, reg):
        out = reg["csv_lookup"].fn(query="RX-240", column="sku_code")
        assert "error" in out.lower()
        assert "part_number" in out, "the error must say which columns exist"

    def test_a_genuine_miss_is_distinguishable_from_a_failure(self, reg):
        """The agent has to be able to tell "not in the catalogue" from
        "the tool call was malformed"."""
        miss = reg["csv_lookup"].fn(query="ZZ-999")
        assert "no rows" in miss.lower()
        assert "error" not in miss.lower()


def test_a_failed_tool_call_is_not_authoritative_absence():
    """The runtime must tell the agent not to conclude non-existence from an
    empty tool result, which is how the RX-240 answer went wrong."""
    from pathlib import Path as _P
    text = (_P(__file__).resolve().parent.parent / "forge/runner.py").read_text()
    assert "not evidence the information is absent" in text
