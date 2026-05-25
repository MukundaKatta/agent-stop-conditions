"""Composable stop conditions for agent loops.

Each condition is callable: ``cond(response) -> bool`` where True means stop.
Conditions can be combined with ``AnyOf``, ``AllOf``, and ``Not``.

Zero dependencies — standard library only.
"""

from __future__ import annotations

import re
from typing import Any, Callable


# ---------------------------------------------------------------------------
# Base
# ---------------------------------------------------------------------------

class StopCondition:
    """Base class for agent loop stop conditions.

    Subclass and implement ``__call__`` to create custom conditions.
    Conditions are composable via ``|`` (AnyOf), ``&`` (AllOf), ``~`` (Not).
    """

    def __call__(self, response: Any) -> bool:
        raise NotImplementedError

    def __or__(self, other: "StopCondition") -> "AnyOf":
        return AnyOf(self, other)

    def __and__(self, other: "StopCondition") -> "AllOf":
        return AllOf(self, other)

    def __invert__(self) -> "Not":
        return Not(self)

    def check(self, response: Any) -> bool:
        """Same as calling the condition directly."""
        return self(response)


# ---------------------------------------------------------------------------
# Helpers for extracting text and tool use from response
# ---------------------------------------------------------------------------

def _get_text(response: Any) -> str:
    """Extract all text from a response object or content list."""
    content = _get_content(response)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif hasattr(block, "text") and getattr(block, "type", None) == "text":
                parts.append(block.text)
        return " ".join(parts)
    return ""


def _get_content(response: Any) -> Any:
    """Normalize response to content."""
    if response is None:
        return ""
    if isinstance(response, (str, list)):
        return response
    if isinstance(response, dict):
        return response.get("content", "")
    # SDK object
    return getattr(response, "content", "")


def _get_stop_reason(response: Any) -> str:
    """Extract stop_reason from a response."""
    if isinstance(response, dict):
        return response.get("stop_reason", "") or ""
    return getattr(response, "stop_reason", "") or ""


def _get_tool_uses(response: Any) -> list[dict[str, Any]]:
    """Return list of tool_use blocks from response."""
    content = _get_content(response)
    if isinstance(content, list):
        result = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                result.append(block)
            elif hasattr(block, "type") and getattr(block, "type", None) == "tool_use":
                result.append({"type": "tool_use", "name": getattr(block, "name", ""), "id": getattr(block, "id", "")})
        return result
    return []


# ---------------------------------------------------------------------------
# Built-in conditions
# ---------------------------------------------------------------------------

class StopOnText(StopCondition):
    """Stop when the response text contains a specific string."""

    def __init__(self, text: str, *, case_sensitive: bool = False) -> None:
        self.text = text
        self.case_sensitive = case_sensitive

    def __call__(self, response: Any) -> bool:
        resp_text = _get_text(response)
        if not self.case_sensitive:
            return self.text.lower() in resp_text.lower()
        return self.text in resp_text

    def __repr__(self) -> str:
        return f"StopOnText({self.text!r})"


class StopOnRegex(StopCondition):
    """Stop when the response text matches a regex pattern."""

    def __init__(self, pattern: str, *, flags: int = re.IGNORECASE) -> None:
        self.pattern = pattern
        self.flags = flags
        self._re = re.compile(pattern, flags)

    def __call__(self, response: Any) -> bool:
        return bool(self._re.search(_get_text(response)))

    def __repr__(self) -> str:
        return f"StopOnRegex({self.pattern!r})"


class StopOnToolUse(StopCondition):
    """Stop when the response includes a tool_use block (any tool, or a specific one)."""

    def __init__(self, tool_name: str | None = None) -> None:
        self.tool_name = tool_name

    def __call__(self, response: Any) -> bool:
        tools = _get_tool_uses(response)
        if not tools:
            return False
        if self.tool_name is None:
            return True
        return any(t.get("name") == self.tool_name for t in tools)

    def __repr__(self) -> str:
        return f"StopOnToolUse({self.tool_name!r})"


class StopOnNoTools(StopCondition):
    """Stop when the response contains no tool_use blocks (task complete signal)."""

    def __call__(self, response: Any) -> bool:
        return len(_get_tool_uses(response)) == 0

    def __repr__(self) -> str:
        return "StopOnNoTools()"


class StopOnStopReason(StopCondition):
    """Stop when the response has a specific stop_reason (e.g., 'end_turn', 'max_tokens')."""

    def __init__(self, *reasons: str) -> None:
        self.reasons = set(reasons)

    def __call__(self, response: Any) -> bool:
        return _get_stop_reason(response) in self.reasons

    def __repr__(self) -> str:
        return f"StopOnStopReason({', '.join(sorted(self.reasons))})"


class StopAfterN(StopCondition):
    """Stop after this condition has been called N times (regardless of response content)."""

    def __init__(self, n: int) -> None:
        if n < 1:
            raise ValueError("n must be >= 1")
        self.n = n
        self._count = 0

    def __call__(self, response: Any) -> bool:
        self._count += 1
        return self._count >= self.n

    def reset(self) -> "StopAfterN":
        self._count = 0
        return self

    @property
    def count(self) -> int:
        return self._count

    def __repr__(self) -> str:
        return f"StopAfterN(n={self.n}, count={self._count})"


class StopOnCustom(StopCondition):
    """Wrap any callable as a stop condition."""

    def __init__(self, fn: Callable[[Any], bool], *, name: str = "") -> None:
        self._fn = fn
        self._name = name or getattr(fn, "__name__", "custom")

    def __call__(self, response: Any) -> bool:
        return bool(self._fn(response))

    def __repr__(self) -> str:
        return f"StopOnCustom({self._name!r})"


# ---------------------------------------------------------------------------
# Combinators
# ---------------------------------------------------------------------------

class AnyOf(StopCondition):
    """Stop if ANY of the given conditions returns True."""

    def __init__(self, *conditions: StopCondition) -> None:
        self.conditions = list(conditions)

    def __call__(self, response: Any) -> bool:
        return any(c(response) for c in self.conditions)

    def __repr__(self) -> str:
        return f"AnyOf({', '.join(repr(c) for c in self.conditions)})"


class AllOf(StopCondition):
    """Stop only if ALL of the given conditions return True."""

    def __init__(self, *conditions: StopCondition) -> None:
        self.conditions = list(conditions)

    def __call__(self, response: Any) -> bool:
        return all(c(response) for c in self.conditions)

    def __repr__(self) -> str:
        return f"AllOf({', '.join(repr(c) for c in self.conditions)})"


class Not(StopCondition):
    """Invert a stop condition."""

    def __init__(self, condition: StopCondition) -> None:
        self.condition = condition

    def __call__(self, response: Any) -> bool:
        return not self.condition(response)

    def __repr__(self) -> str:
        return f"Not({self.condition!r})"


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------

def any_of(*conditions: StopCondition) -> AnyOf:
    return AnyOf(*conditions)


def all_of(*conditions: StopCondition) -> AllOf:
    return AllOf(*conditions)


def not_(condition: StopCondition) -> Not:
    return Not(condition)
