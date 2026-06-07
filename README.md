# agent-stop-conditions

Composable stop conditions for agent loops. Zero dependencies, standard library only.

When you run an LLM agent in a loop, you need to decide *when to stop*: the model
said the task is complete, it stopped requesting tools, it hit a turn limit, or it
emitted some sentinel text. `agent-stop-conditions` gives you small, reusable
predicates for exactly that — and lets you combine them with `|`, `&`, and `~`.

## Install

```bash
pip install agent-stop-conditions
```

Requires Python 3.10+. No third-party dependencies.

## Quick start

Every condition is a callable: `cond(response) -> bool`, where `True` means *stop*.
A `response` can be:

- a plain string,
- a `dict` shaped like an Anthropic Messages API response
  (`{"content": [...], "stop_reason": "..."}`), or
- an SDK response object exposing `.content` / `.stop_reason` attributes.

```python
from agent_stop_conditions import StopOnText, StopOnNoTools, StopAfterN, AnyOf

stop = AnyOf(
    StopOnText("TASK COMPLETE"),
    StopOnNoTools(),
    StopAfterN(50),
)

while True:
    response = client.messages.create(...)   # your LLM call
    if stop(response):
        break
    # ...handle tool calls, append to history, etc.
```

### Runnable example (no API needed)

The conditions work on ordinary dicts, so you can try them without any network call:

```python
from agent_stop_conditions import StopOnText, StopOnToolUse, StopAfterN

done = StopOnText("done")               # case-insensitive by default
used_search = StopOnToolUse("search")
budget = StopAfterN(3)

text_turn = {"content": [{"type": "text", "text": "All done!"}]}
tool_turn = {"content": [{"type": "tool_use", "name": "search", "id": "t1"}]}

assert done(text_turn) is True
assert done(tool_turn) is False
assert used_search(tool_turn) is True

# StopAfterN is stateful: it counts how many times it has been called.
assert budget(text_turn) is False   # call 1
assert budget(text_turn) is False   # call 2
assert budget(text_turn) is True    # call 3 -> hit the budget
budget.reset()                      # back to zero
```

## Built-in conditions

| Condition | Stops when |
|-----------|-----------|
| `StopOnText(text, *, case_sensitive=False)` | response text contains `text` |
| `StopOnRegex(pattern, *, flags=re.IGNORECASE)` | response text matches `pattern` |
| `StopOnToolUse(tool_name=None)` | response includes a `tool_use` block (any tool, or the named one) |
| `StopOnNoTools()` | response has no `tool_use` blocks (a common "task complete" signal) |
| `StopOnStopReason(*reasons)` | `stop_reason` is one of `reasons` (e.g. `"end_turn"`, `"max_tokens"`) |
| `StopAfterN(n)` | the condition has been called `n` times (a turn budget) |
| `StopOnCustom(fn, *, name="")` | `fn(response)` returns truthy |

## Combinators

```python
from agent_stop_conditions import AnyOf, AllOf, Not, StopOnText, StopOnNoTools, StopOnStopReason, StopAfterN

# Any condition triggers stop
cond = StopOnText("done") | StopAfterN(50)

# All conditions must trigger
cond = StopOnStopReason("end_turn") & StopOnNoTools()

# Invert
cond = ~StopOnToolUse()              # stop when there are NO tools

# Explicit forms (equivalent to the operators)
cond = AnyOf(StopOnText("done"), StopOnText("abort"))
cond = AllOf(StopOnStopReason("end_turn"), StopOnNoTools())
cond = Not(StopOnText("continue"))
```

Lowercase factory helpers `any_of(...)`, `all_of(...)`, and `not_(...)` are also
exported for those who prefer functions over classes.

## API reference

### `StopCondition`

Base class. Subclass it and implement `__call__(self, response) -> bool` to build
your own condition; subclasses automatically support `|`, `&`, `~`, and a
`.check(response)` alias.

```python
from agent_stop_conditions import StopCondition

class StopOnError(StopCondition):
    def __call__(self, response):
        return "error" in str(response).lower()
```

### `StopAfterN`

Stateful turn budget. Raises `ValueError` if `n < 1`.

- `.count` — number of times the condition has been called.
- `.reset()` — reset the counter to zero (returns `self`, so it is chainable).

### Response parsing

Text and tool-use extraction is tolerant of both dict-shaped responses and
attribute-style SDK objects, and `None`/empty content never raises — it simply
reports "no text" / "no tools".

## Running the tests

The test suite uses only the standard-library `unittest` module and runs straight
from a checkout (no install required):

```bash
python3 -m unittest discover -s tests
```

## License

MIT — see [LICENSE](LICENSE).
