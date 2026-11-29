"""Tool invocation inside the runtime.

Tool *selection* decides what gets attached; this is what happens when a
question arrives. The gap these tests close: `csv_lookup` and `calculator`
were being attached to the spares agent and then never called, because the
runtime only pre-fetched zero-argument tools. The brief asks the agent to work
out an extended price, so a 7B was doing the arithmetic in its head while a
calculator sat attached and unused.

The planner is a model call, so what is tested here is the validation around
it: a wrong plan must degrade to no call, never to an exception.
"""
from pathlib import Path

import pytest

from forge.docs import load_folder
from forge.llm import LLMError
from forge.runner import MAX_TOOL_CALLS, AgentRuntime, _ToolCall, _ToolPlan
from forge.schemas import AgentDefinition, RetrievalConfig

ROOT = Path(__file__).resolve().parent.parent
SPARES = ROOT / "demos/spares/documents"


class FakeLLM:
    """Returns a scripted tool plan; records whether it was asked at all."""

    def __init__(self, plan=None, fail=False):
        self.plan = plan or _ToolPlan()
        self.fail = fail
        self.structured_calls = 0

    def structured(self, system, user, schema, **kw):
        self.structured_calls += 1
        if self.fail:
            raise LLMError("planner failed")
        return self.plan

    def text(self, system, user, **kw):
        return "answer"


def _runtime(llm, tools):
    definition = AgentDefinition(
        name="Spares Desk",
        system_prompt="Answer only from the retrieved context provided." * 2,
        retrieval=RetrievalConfig(strategy="bm25", top_k=4),
        tools=tools,
    )
    return AgentRuntime(definition, load_folder(SPARES), llm, doc_folder=SPARES)


# -- argument coercion -----------------------------------------------------

def test_declared_arguments_are_coerced_to_their_types():
    rt = _runtime(FakeLLM(), ["csv_lookup"])
    tool = rt.registry["csv_lookup"]
    out = rt._coerce(tool, {"query": "RX-240", "limit": "3"})
    assert out == {"query": "RX-240", "limit": 3}
    assert isinstance(out["limit"], int)


def test_undeclared_arguments_are_dropped():
    """An invented keyword must not reach the tool."""
    rt = _runtime(FakeLLM(), ["csv_lookup"])
    out = rt._coerce(rt.registry["csv_lookup"], {"query": "RX-240", "sort_by": "price"})
    assert out == {"query": "RX-240"}


def test_unparseable_numeric_argument_is_omitted_not_fatal():
    rt = _runtime(FakeLLM(), ["csv_lookup"])
    out = rt._coerce(rt.registry["csv_lookup"], {"query": "x", "limit": "a few"})
    assert out == {"query": "x"}


def test_empty_values_are_omitted():
    rt = _runtime(FakeLLM(), ["calculator"])
    assert rt._coerce(rt.registry["calculator"], {"expression": "   "}) == {}


# -- planning --------------------------------------------------------------

def test_planner_is_not_called_when_no_arg_taking_tool_is_attached():
    """The HR agent has no tools, so it must not pay for a planning call on
    every one of 34 eval cases."""
    llm = FakeLLM()
    rt = _runtime(llm, [])
    assert rt._plan_tool_calls("How much annual leave?") == []
    assert llm.structured_calls == 0


def test_zero_argument_tool_does_not_trigger_the_planner():
    llm = FakeLLM()
    rt = _runtime(llm, ["current_date"])
    assert rt._plan_tool_calls("What is today?") == []
    assert llm.structured_calls == 0


def test_call_to_an_unattached_tool_is_discarded():
    """The model may name a tool that exists in the registry but was not
    attached to this agent. Selection is a decision; the runtime enforces it."""
    llm = FakeLLM(_ToolPlan(calls=[_ToolCall(tool="weather",
                                             arguments={"latitude": "1", "longitude": "2"})]))
    rt = _runtime(llm, ["calculator"])
    assert rt._plan_tool_calls("Will it rain?") == []


def test_invented_tool_name_is_discarded():
    llm = FakeLLM(_ToolPlan(calls=[_ToolCall(tool="sql_query", arguments={"q": "x"})]))
    rt = _runtime(llm, ["csv_lookup"])
    assert rt._plan_tool_calls("lookup") == []


def test_plan_is_capped():
    calls = [_ToolCall(tool="calculator", arguments={"expression": f"{i}+1"})
             for i in range(10)]
    rt = _runtime(FakeLLM(_ToolPlan(calls=calls)), ["calculator"])
    assert len(rt._plan_tool_calls("lots of sums")) == MAX_TOOL_CALLS


def test_planner_failure_degrades_to_no_tools():
    """A failed planning call must not fail the answer."""
    rt = _runtime(FakeLLM(fail=True), ["calculator"])
    assert rt._plan_tool_calls("2+2?") == []


# -- execution -------------------------------------------------------------

def test_planned_calculator_actually_runs_and_is_reported():
    """The gap this file exists for: an attached calculator must compute."""
    llm = FakeLLM(_ToolPlan(calls=[
        _ToolCall(tool="calculator", arguments={"expression": "412.50 * 12"})]))
    rt = _runtime(llm, ["calculator"])
    text, used, _ = rt._tool_block("What do twelve of RX-240 cost?")
    assert "4950" in text
    assert used == ["calculator"]


def test_planned_csv_lookup_actually_runs():
    llm = FakeLLM(_ToolPlan(calls=[
        _ToolCall(tool="csv_lookup", arguments={"query": "RX-240"})]))
    rt = _runtime(llm, ["csv_lookup"])
    text, used, _ = rt._tool_block("What does RX-240 cost?")
    assert "Fuel injector nozzle" in text and "412.5" in text
    assert used == ["csv_lookup"]


def test_missing_required_argument_is_recorded_not_raised():
    llm = FakeLLM(_ToolPlan(calls=[_ToolCall(tool="calculator", arguments={})]))
    rt = _runtime(llm, ["calculator"])
    text, used, _ = rt._tool_block("compute something")
    assert "not called" in text
    assert used == [], "a tool that could not run must not be reported as used"


def test_tool_error_is_captured_not_raised():
    """An injection attempt returns a refusal string, which belongs in the
    context as a visible failure rather than crashing the eval."""
    llm = FakeLLM(_ToolPlan(calls=[
        _ToolCall(tool="calculator", arguments={"expression": "__import__('os')"})]))
    rt = _runtime(llm, ["calculator"])
    text, _, _ = rt._tool_block("evaluate this")
    assert "error" in text.lower()


def test_zero_argument_tool_is_fetched_unconditionally():
    rt = _runtime(FakeLLM(), ["current_date"])
    text, used, _ = rt._tool_block("anything")
    assert "current_date:" in text
    assert used == ["current_date"]


def test_tools_used_reflects_what_ran_not_what_was_attached():
    """`tools_used` previously listed every attached tool whether or not it
    was invoked, which made the artifacts overstate what happened."""
    llm = FakeLLM(_ToolPlan(calls=[]))
    rt = _runtime(llm, ["calculator", "csv_lookup"])
    _, used, _ = rt._tool_block("How much annual leave do I get?")
    assert used == []
