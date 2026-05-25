"""Tests for agent-stop-conditions."""

import re

import pytest

from agent_stop_conditions import (
    AllOf,
    AnyOf,
    Not,
    StopAfterN,
    StopCondition,
    StopOnCustom,
    StopOnNoTools,
    StopOnRegex,
    StopOnStopReason,
    StopOnText,
    StopOnToolUse,
    all_of,
    any_of,
    not_,
)


# ---------------------------------------------------------------------------
# Helpers — fake responses
# ---------------------------------------------------------------------------

def text_response(text: str) -> dict:
    return {"content": [{"type": "text", "text": text}]}


def tool_response(tool_name: str, tool_id: str = "tu_001") -> dict:
    return {
        "content": [
            {"type": "tool_use", "id": tool_id, "name": tool_name, "input": {}},
        ],
        "stop_reason": "tool_use",
    }


def mixed_response(text: str, tool_name: str) -> dict:
    return {
        "content": [
            {"type": "text", "text": text},
            {"type": "tool_use", "id": "tu_001", "name": tool_name, "input": {}},
        ],
        "stop_reason": "tool_use",
    }


def end_turn_response(text: str = "Done.") -> dict:
    return {"content": [{"type": "text", "text": text}], "stop_reason": "end_turn"}


# ---------------------------------------------------------------------------
# StopOnText
# ---------------------------------------------------------------------------

def test_stop_on_text_match():
    cond = StopOnText("DONE")
    assert cond(text_response("Task DONE.")) is True

def test_stop_on_text_no_match():
    cond = StopOnText("DONE")
    assert cond(text_response("Still working.")) is False

def test_stop_on_text_case_insensitive():
    cond = StopOnText("done", case_sensitive=False)
    assert cond(text_response("Task DONE.")) is True

def test_stop_on_text_case_sensitive_no_match():
    cond = StopOnText("DONE", case_sensitive=True)
    assert cond(text_response("Task done.")) is False

def test_stop_on_text_case_sensitive_match():
    cond = StopOnText("DONE", case_sensitive=True)
    assert cond(text_response("Task DONE.")) is True

def test_stop_on_text_string_response():
    cond = StopOnText("complete")
    assert cond("Task complete.") is True

def test_stop_on_text_empty_response():
    cond = StopOnText("done")
    assert cond(text_response("")) is False

# ---------------------------------------------------------------------------
# StopOnRegex
# ---------------------------------------------------------------------------

def test_stop_on_regex_match():
    cond = StopOnRegex(r"Task\s+\d+\s+complete")
    assert cond(text_response("Task 7 complete.")) is True

def test_stop_on_regex_no_match():
    cond = StopOnRegex(r"^\[FINAL\]")
    assert cond(text_response("Just text")) is False

def test_stop_on_regex_case_insensitive_default():
    cond = StopOnRegex("done")
    assert cond(text_response("DONE")) is True

def test_stop_on_regex_case_sensitive():
    cond = StopOnRegex("DONE", flags=0)
    assert cond(text_response("done")) is False

# ---------------------------------------------------------------------------
# StopOnToolUse
# ---------------------------------------------------------------------------

def test_stop_on_any_tool():
    cond = StopOnToolUse()
    assert cond(tool_response("search")) is True

def test_stop_on_no_tool_in_text_response():
    cond = StopOnToolUse()
    assert cond(text_response("No tools here.")) is False

def test_stop_on_specific_tool_match():
    cond = StopOnToolUse("search")
    assert cond(tool_response("search")) is True

def test_stop_on_specific_tool_no_match():
    cond = StopOnToolUse("write_file")
    assert cond(tool_response("search")) is False

def test_stop_on_tool_use_mixed_content():
    cond = StopOnToolUse("search")
    assert cond(mixed_response("thinking...", "search")) is True

# ---------------------------------------------------------------------------
# StopOnNoTools
# ---------------------------------------------------------------------------

def test_stop_on_no_tools_when_no_tools():
    cond = StopOnNoTools()
    assert cond(text_response("All done.")) is True

def test_stop_on_no_tools_when_has_tool():
    cond = StopOnNoTools()
    assert cond(tool_response("search")) is False

def test_stop_on_no_tools_empty():
    cond = StopOnNoTools()
    assert cond({}) is True  # no content, no tools

# ---------------------------------------------------------------------------
# StopOnStopReason
# ---------------------------------------------------------------------------

def test_stop_on_end_turn():
    cond = StopOnStopReason("end_turn")
    assert cond(end_turn_response()) is True

def test_stop_on_tool_use_reason():
    cond = StopOnStopReason("tool_use")
    assert cond(tool_response("search")) is True

def test_stop_on_wrong_reason():
    cond = StopOnStopReason("end_turn")
    assert cond(tool_response("search")) is False

def test_stop_on_multiple_reasons():
    cond = StopOnStopReason("end_turn", "max_tokens")
    assert cond({"stop_reason": "max_tokens"}) is True
    assert cond({"stop_reason": "end_turn"}) is True
    assert cond({"stop_reason": "tool_use"}) is False

def test_stop_on_stop_reason_none():
    cond = StopOnStopReason("end_turn")
    assert cond({"stop_reason": None}) is False

# ---------------------------------------------------------------------------
# StopAfterN
# ---------------------------------------------------------------------------

def test_stop_after_n_at_n():
    cond = StopAfterN(3)
    cond({})
    cond({})
    assert cond({}) is True  # 3rd call

def test_stop_after_n_before_n():
    cond = StopAfterN(3)
    cond({})
    assert cond({}) is False  # 2nd call

def test_stop_after_n_first_call_n1():
    cond = StopAfterN(1)
    assert cond({}) is True

def test_stop_after_n_count():
    cond = StopAfterN(5)
    cond({})
    cond({})
    assert cond.count == 2

def test_stop_after_n_reset():
    cond = StopAfterN(2)
    cond({})
    cond({})
    cond.reset()
    assert cond.count == 0
    assert cond({}) is False  # back to 1st call

def test_stop_after_n_zero_raises():
    with pytest.raises(ValueError):
        StopAfterN(0)

# ---------------------------------------------------------------------------
# StopOnCustom
# ---------------------------------------------------------------------------

def test_stop_on_custom_true():
    cond = StopOnCustom(lambda r: True)
    assert cond({}) is True

def test_stop_on_custom_false():
    cond = StopOnCustom(lambda r: False)
    assert cond({}) is False

def test_stop_on_custom_uses_response():
    cond = StopOnCustom(lambda r: r.get("done", False))
    assert cond({"done": True}) is True
    assert cond({"done": False}) is False

# ---------------------------------------------------------------------------
# AnyOf / any_of
# ---------------------------------------------------------------------------

def test_any_of_first_true():
    cond = AnyOf(StopOnText("done"), StopOnText("complete"))
    assert cond(text_response("task done")) is True

def test_any_of_second_true():
    cond = AnyOf(StopOnText("done"), StopOnText("complete"))
    assert cond(text_response("task complete")) is True

def test_any_of_none_true():
    cond = AnyOf(StopOnText("done"), StopOnText("complete"))
    assert cond(text_response("still running")) is False

def test_any_of_factory():
    cond = any_of(StopOnText("x"), StopOnText("y"))
    assert cond(text_response("x")) is True

def test_pipe_operator():
    cond = StopOnText("done") | StopOnText("complete")
    assert isinstance(cond, AnyOf)
    assert cond(text_response("done")) is True

# ---------------------------------------------------------------------------
# AllOf / all_of
# ---------------------------------------------------------------------------

def test_all_of_both_true():
    cond = AllOf(StopOnStopReason("end_turn"), StopOnNoTools())
    assert cond(end_turn_response()) is True

def test_all_of_one_false():
    cond = AllOf(StopOnStopReason("end_turn"), StopOnToolUse())
    assert cond(end_turn_response()) is False  # no tools in end_turn_response

def test_all_of_factory():
    cond = all_of(StopOnText("done"), StopOnNoTools())
    assert cond(end_turn_response("done")) is True

def test_and_operator():
    cond = StopOnText("done") & StopOnNoTools()
    assert isinstance(cond, AllOf)

# ---------------------------------------------------------------------------
# Not / not_
# ---------------------------------------------------------------------------

def test_not_inverts_true():
    cond = Not(StopOnText("done"))
    assert cond(text_response("done")) is False

def test_not_inverts_false():
    cond = Not(StopOnText("done"))
    assert cond(text_response("still going")) is True

def test_not_factory():
    cond = not_(StopOnToolUse())
    assert cond(text_response("no tools")) is True

def test_invert_operator():
    cond = ~StopOnText("done")
    assert isinstance(cond, Not)

# ---------------------------------------------------------------------------
# Composability
# ---------------------------------------------------------------------------

def test_complex_composition():
    # Stop if (end_turn AND no tools) OR text contains "ABORT"
    cond = (StopOnStopReason("end_turn") & StopOnNoTools()) | StopOnText("ABORT")
    assert cond(end_turn_response()) is True
    assert cond(text_response("ABORT mission")) is True
    assert cond(text_response("keep going")) is False

def test_nested_not_any():
    cond = ~AnyOf(StopOnText("error"), StopOnText("fail"))
    assert cond(text_response("success")) is True
    assert cond(text_response("error occurred")) is False

# ---------------------------------------------------------------------------
# check() alias
# ---------------------------------------------------------------------------

def test_check_method():
    cond = StopOnText("done")
    assert cond.check(text_response("done")) is True
    assert cond.check(text_response("running")) is False

# ---------------------------------------------------------------------------
# repr
# ---------------------------------------------------------------------------

def test_repr_stop_on_text():
    assert "StopOnText" in repr(StopOnText("done"))

def test_repr_any_of():
    assert "AnyOf" in repr(AnyOf(StopOnText("x"), StopOnText("y")))

def test_repr_not():
    assert "Not" in repr(Not(StopOnText("x")))
