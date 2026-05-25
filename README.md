# agent-stop-conditions

Composable stop conditions for agent loops. Zero dependencies.

## Install

```bash
pip install agent-stop-conditions
```

## Usage

```python
from agent_stop_conditions import StopOnText, StopOnNoTools, StopAfterN, AnyOf

stop = AnyOf(
    StopOnText("TASK COMPLETE"),
    StopOnNoTools(),
    StopAfterN(50),
)

while True:
    response = client.messages.create(...)
    if stop(response):
        break
    # handle tool calls...
```

## Built-in conditions

| Condition | Stops when |
|-----------|-----------|
| `StopOnText(text)` | response text contains string |
| `StopOnRegex(pattern)` | response text matches regex |
| `StopOnToolUse(name=None)` | response includes a tool_use block |
| `StopOnNoTools()` | response has no tool_use blocks |
| `StopOnStopReason(*reasons)` | stop_reason matches |
| `StopAfterN(n)` | condition called N times total |
| `StopOnCustom(fn)` | fn(response) returns True |

## Combinators

```python
# Any condition triggers stop
cond = StopOnText("done") | StopAfterN(50)

# All conditions must trigger
cond = StopOnStopReason("end_turn") & StopOnNoTools()

# Invert
cond = ~StopOnToolUse()  # stop when there are no tools

# Explicit
cond = AnyOf(StopOnText("done"), StopOnText("abort"))
cond = AllOf(StopOnStopReason("end_turn"), StopOnNoTools())
cond = Not(StopOnText("continue"))
```

## Zero dependencies

Standard library only: `re`. Nothing else.
