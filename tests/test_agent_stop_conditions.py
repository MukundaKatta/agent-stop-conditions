"""Tests for agent-stop-conditions.

Uses the Python standard-library :mod:`unittest` only (no third-party deps).
Run with::

    python3 -m unittest discover -s tests
"""

import os
import sys
import unittest

# Make the ``src/`` layout package importable when running straight from a
# checkout (e.g. ``python3 -m unittest discover -s tests``) without first
# installing the package. ``unittest`` discovery imports this file as a
# top-level module, so the path setup must live here rather than in
# ``tests/__init__.py``.
_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from agent_stop_conditions import (  # noqa: E402  (import after sys.path setup)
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


class _Block:
    """Minimal stand-in for an SDK content block (attribute access)."""

    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)


class _SDKResponse:
    """Minimal stand-in for an SDK response object (attribute access)."""

    def __init__(self, content, stop_reason=None):
        self.content = content
        self.stop_reason = stop_reason


# ---------------------------------------------------------------------------
# StopOnText
# ---------------------------------------------------------------------------

class TestStopOnText(unittest.TestCase):
    def test_match(self):
        self.assertTrue(StopOnText("DONE")(text_response("Task DONE.")))

    def test_no_match(self):
        self.assertFalse(StopOnText("DONE")(text_response("Still working.")))

    def test_case_insensitive(self):
        cond = StopOnText("done", case_sensitive=False)
        self.assertTrue(cond(text_response("Task DONE.")))

    def test_case_sensitive_no_match(self):
        cond = StopOnText("DONE", case_sensitive=True)
        self.assertFalse(cond(text_response("Task done.")))

    def test_case_sensitive_match(self):
        cond = StopOnText("DONE", case_sensitive=True)
        self.assertTrue(cond(text_response("Task DONE.")))

    def test_string_response(self):
        self.assertTrue(StopOnText("complete")("Task complete."))

    def test_empty_response(self):
        self.assertFalse(StopOnText("done")(text_response("")))

    def test_none_response(self):
        self.assertFalse(StopOnText("done")(None))

    def test_returns_bool_type(self):
        # The contract is that conditions return a real bool, not a truthy value.
        self.assertIsInstance(StopOnText("done")(text_response("done")), bool)


# ---------------------------------------------------------------------------
# StopOnRegex
# ---------------------------------------------------------------------------

class TestStopOnRegex(unittest.TestCase):
    def test_match(self):
        cond = StopOnRegex(r"Task\s+\d+\s+complete")
        self.assertTrue(cond(text_response("Task 7 complete.")))

    def test_no_match(self):
        cond = StopOnRegex(r"^\[FINAL\]")
        self.assertFalse(cond(text_response("Just text")))

    def test_case_insensitive_default(self):
        self.assertTrue(StopOnRegex("done")(text_response("DONE")))

    def test_case_sensitive(self):
        self.assertFalse(StopOnRegex("DONE", flags=0)(text_response("done")))


# ---------------------------------------------------------------------------
# StopOnToolUse
# ---------------------------------------------------------------------------

class TestStopOnToolUse(unittest.TestCase):
    def test_any_tool(self):
        self.assertTrue(StopOnToolUse()(tool_response("search")))

    def test_no_tool_in_text_response(self):
        self.assertFalse(StopOnToolUse()(text_response("No tools here.")))

    def test_specific_tool_match(self):
        self.assertTrue(StopOnToolUse("search")(tool_response("search")))

    def test_specific_tool_no_match(self):
        self.assertFalse(StopOnToolUse("write_file")(tool_response("search")))

    def test_mixed_content(self):
        self.assertTrue(StopOnToolUse("search")(mixed_response("thinking...", "search")))


# ---------------------------------------------------------------------------
# StopOnNoTools
# ---------------------------------------------------------------------------

class TestStopOnNoTools(unittest.TestCase):
    def test_when_no_tools(self):
        self.assertTrue(StopOnNoTools()(text_response("All done.")))

    def test_when_has_tool(self):
        self.assertFalse(StopOnNoTools()(tool_response("search")))

    def test_empty(self):
        self.assertTrue(StopOnNoTools()({}))  # no content, no tools


# ---------------------------------------------------------------------------
# StopOnStopReason
# ---------------------------------------------------------------------------

class TestStopOnStopReason(unittest.TestCase):
    def test_end_turn(self):
        self.assertTrue(StopOnStopReason("end_turn")(end_turn_response()))

    def test_tool_use_reason(self):
        self.assertTrue(StopOnStopReason("tool_use")(tool_response("search")))

    def test_wrong_reason(self):
        self.assertFalse(StopOnStopReason("end_turn")(tool_response("search")))

    def test_multiple_reasons(self):
        cond = StopOnStopReason("end_turn", "max_tokens")
        self.assertTrue(cond({"stop_reason": "max_tokens"}))
        self.assertTrue(cond({"stop_reason": "end_turn"}))
        self.assertFalse(cond({"stop_reason": "tool_use"}))

    def test_none_reason(self):
        self.assertFalse(StopOnStopReason("end_turn")({"stop_reason": None}))


# ---------------------------------------------------------------------------
# StopAfterN
# ---------------------------------------------------------------------------

class TestStopAfterN(unittest.TestCase):
    def test_at_n(self):
        cond = StopAfterN(3)
        cond({})
        cond({})
        self.assertTrue(cond({}))  # 3rd call

    def test_before_n(self):
        cond = StopAfterN(3)
        cond({})
        self.assertFalse(cond({}))  # 2nd call

    def test_first_call_n1(self):
        self.assertTrue(StopAfterN(1)({}))

    def test_count(self):
        cond = StopAfterN(5)
        cond({})
        cond({})
        self.assertEqual(cond.count, 2)

    def test_reset(self):
        cond = StopAfterN(2)
        cond({})
        cond({})
        returned = cond.reset()
        self.assertIs(returned, cond)  # reset() is chainable
        self.assertEqual(cond.count, 0)
        self.assertFalse(cond({}))  # back to 1st call

    def test_zero_raises(self):
        with self.assertRaises(ValueError):
            StopAfterN(0)

    def test_negative_raises(self):
        with self.assertRaises(ValueError):
            StopAfterN(-5)


# ---------------------------------------------------------------------------
# StopOnCustom
# ---------------------------------------------------------------------------

class TestStopOnCustom(unittest.TestCase):
    def test_true(self):
        self.assertTrue(StopOnCustom(lambda r: True)({}))

    def test_false(self):
        self.assertFalse(StopOnCustom(lambda r: False)({}))

    def test_uses_response(self):
        cond = StopOnCustom(lambda r: r.get("done", False))
        self.assertTrue(cond({"done": True}))
        self.assertFalse(cond({"done": False}))

    def test_coerces_to_bool(self):
        # A truthy non-bool return value is coerced to a real bool.
        cond = StopOnCustom(lambda r: "yes")
        result = cond({})
        self.assertIs(result, True)

    def test_explicit_name_in_repr(self):
        cond = StopOnCustom(lambda r: True, name="my_check")
        self.assertIn("my_check", repr(cond))


# ---------------------------------------------------------------------------
# AnyOf / any_of
# ---------------------------------------------------------------------------

class TestAnyOf(unittest.TestCase):
    def test_first_true(self):
        cond = AnyOf(StopOnText("done"), StopOnText("complete"))
        self.assertTrue(cond(text_response("task done")))

    def test_second_true(self):
        cond = AnyOf(StopOnText("done"), StopOnText("complete"))
        self.assertTrue(cond(text_response("task complete")))

    def test_none_true(self):
        cond = AnyOf(StopOnText("done"), StopOnText("complete"))
        self.assertFalse(cond(text_response("still running")))

    def test_factory(self):
        self.assertTrue(any_of(StopOnText("x"), StopOnText("y"))(text_response("x")))

    def test_pipe_operator(self):
        cond = StopOnText("done") | StopOnText("complete")
        self.assertIsInstance(cond, AnyOf)
        self.assertTrue(cond(text_response("done")))

    def test_empty_any_of_is_false(self):
        # any() over no conditions is False — never stops.
        self.assertFalse(AnyOf()({}))


# ---------------------------------------------------------------------------
# AllOf / all_of
# ---------------------------------------------------------------------------

class TestAllOf(unittest.TestCase):
    def test_both_true(self):
        cond = AllOf(StopOnStopReason("end_turn"), StopOnNoTools())
        self.assertTrue(cond(end_turn_response()))

    def test_one_false(self):
        cond = AllOf(StopOnStopReason("end_turn"), StopOnToolUse())
        self.assertFalse(cond(end_turn_response()))  # no tools in end_turn_response

    def test_factory(self):
        cond = all_of(StopOnText("done"), StopOnNoTools())
        self.assertTrue(cond(end_turn_response("done")))

    def test_and_operator(self):
        cond = StopOnText("done") & StopOnNoTools()
        self.assertIsInstance(cond, AllOf)

    def test_empty_all_of_is_true(self):
        # all() over no conditions is True — always stops.
        self.assertTrue(AllOf()({}))


# ---------------------------------------------------------------------------
# Not / not_
# ---------------------------------------------------------------------------

class TestNot(unittest.TestCase):
    def test_inverts_true(self):
        self.assertFalse(Not(StopOnText("done"))(text_response("done")))

    def test_inverts_false(self):
        self.assertTrue(Not(StopOnText("done"))(text_response("still going")))

    def test_factory(self):
        self.assertTrue(not_(StopOnToolUse())(text_response("no tools")))

    def test_invert_operator(self):
        self.assertIsInstance(~StopOnText("done"), Not)


# ---------------------------------------------------------------------------
# Composability
# ---------------------------------------------------------------------------

class TestComposability(unittest.TestCase):
    def test_complex_composition(self):
        # Stop if (end_turn AND no tools) OR text contains "ABORT"
        cond = (StopOnStopReason("end_turn") & StopOnNoTools()) | StopOnText("ABORT")
        self.assertTrue(cond(end_turn_response()))
        self.assertTrue(cond(text_response("ABORT mission")))
        self.assertFalse(cond(text_response("keep going")))

    def test_nested_not_any(self):
        cond = ~AnyOf(StopOnText("error"), StopOnText("fail"))
        self.assertTrue(cond(text_response("success")))
        self.assertFalse(cond(text_response("error occurred")))


# ---------------------------------------------------------------------------
# SDK-style (attribute-access) responses
# ---------------------------------------------------------------------------

class TestSDKObjectResponses(unittest.TestCase):
    def test_text_from_sdk_object(self):
        resp = _SDKResponse(content=[_Block(type="text", text="Task DONE.")])
        self.assertTrue(StopOnText("done")(resp))

    def test_tool_use_from_sdk_object(self):
        resp = _SDKResponse(
            content=[_Block(type="tool_use", name="search", id="tu_1")],
            stop_reason="tool_use",
        )
        self.assertTrue(StopOnToolUse("search")(resp))
        self.assertFalse(StopOnToolUse("other")(resp))
        self.assertFalse(StopOnNoTools()(resp))

    def test_stop_reason_from_sdk_object(self):
        resp = _SDKResponse(content=[], stop_reason="end_turn")
        self.assertTrue(StopOnStopReason("end_turn")(resp))


# ---------------------------------------------------------------------------
# check() alias
# ---------------------------------------------------------------------------

class TestCheckAlias(unittest.TestCase):
    def test_check_method(self):
        cond = StopOnText("done")
        self.assertTrue(cond.check(text_response("done")))
        self.assertFalse(cond.check(text_response("running")))


# ---------------------------------------------------------------------------
# Base class contract
# ---------------------------------------------------------------------------

class TestBaseClass(unittest.TestCase):
    def test_base_call_raises(self):
        with self.assertRaises(NotImplementedError):
            StopCondition()({})

    def test_subclass_is_composable(self):
        class Always(StopCondition):
            def __call__(self, response):
                return True

        cond = Always() | StopOnText("x")
        self.assertIsInstance(cond, AnyOf)
        self.assertTrue(cond({}))


# ---------------------------------------------------------------------------
# repr
# ---------------------------------------------------------------------------

class TestRepr(unittest.TestCase):
    def test_stop_on_text(self):
        self.assertIn("StopOnText", repr(StopOnText("done")))

    def test_any_of(self):
        self.assertIn("AnyOf", repr(AnyOf(StopOnText("x"), StopOnText("y"))))

    def test_not(self):
        self.assertIn("Not", repr(Not(StopOnText("x"))))

    def test_stop_after_n_shows_count(self):
        cond = StopAfterN(5)
        cond({})
        self.assertIn("count=1", repr(cond))


if __name__ == "__main__":
    unittest.main()
