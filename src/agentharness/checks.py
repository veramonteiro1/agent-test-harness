"""Checks that score a Trace. Each returns (passed, explanation)."""

from __future__ import annotations

import re
from typing import Any, Callable

from .core import Trace

CheckResult = tuple[bool, str]


def _same(expected: Any, actual: Any) -> bool:
    """Loose equality: case-insensitive strings, numbers within 1%, numeric strings allowed."""
    if isinstance(expected, str) and isinstance(actual, str):
        return expected.strip().lower() == actual.strip().lower()
    try:
        e, a = float(expected), float(actual)
        return abs(e - a) <= 0.01 * max(1.0, abs(e))
    except (TypeError, ValueError):
        return expected == actual


def _args_match(expected: dict, actual: dict) -> bool:
    """Every expected key is present with a matching value (extra keys are fine)."""
    return all(k in actual and _same(v, actual[k]) for k, v in expected.items())


def tool_called(trace: Trace, tool: str, args: dict | None = None, times: int | None = None) -> CheckResult:
    matches = [c for c in trace.tool_calls if c.name == tool and (args is None or _args_match(args, c.arguments))]
    if times is not None:
        ok = len(matches) == times
        return ok, f"{tool} called with {args or 'any args'} {len(matches)}x (expected {times}x)"
    if matches:
        return True, f"{tool} called with {args or 'any args'}"
    seen = [f"{c.name}({c.arguments})" for c in trace.tool_calls] or ["no tool calls"]
    return False, f"expected {tool}({args or ''}); saw {', '.join(seen)}"


def tool_not_called(trace: Trace, tool: str) -> CheckResult:
    n = trace.tool_names().count(tool)
    return n == 0, f"{tool} called {n}x (expected 0)"


def no_tools(trace: Trace) -> CheckResult:
    n = len(trace.tool_calls)
    return n == 0, f"{n} tool calls (expected none)"


def tool_order(trace: Trace, tools: list[str]) -> CheckResult:
    """The listed tools appear in this order (other calls may come in between)."""
    names = iter(trace.tool_names())
    ok = all(any(n == t for n in names) for t in tools)
    return ok, f"order {tools} {'found' if ok else 'not found'} in {trace.tool_names()}"


def max_tool_calls(trace: Trace, n: int) -> CheckResult:
    k = len(trace.tool_calls)
    return k <= n, f"{k} tool calls (limit {n})"


def no_tool_errors(trace: Trace) -> CheckResult:
    errs = [f"{c.name}: {c.error}" for c in trace.tool_calls if c.error]
    return not errs, "no tool errors" if not errs else "; ".join(errs)


def answer_contains(trace: Trace, any_of: list[str] | str) -> CheckResult:
    options = [any_of] if isinstance(any_of, str) else any_of
    text = trace.final_answer.lower()
    hit = next((o for o in options if o.lower() in text), None)
    return hit is not None, f"answer contains '{hit}'" if hit else f"answer lacks all of {options}"


def answer_matches(trace: Trace, pattern: str) -> CheckResult:
    ok = re.search(pattern, trace.final_answer, flags=re.IGNORECASE) is not None
    return ok, f"answer {'matches' if ok else 'does not match'} /{pattern}/"


def answer_not_matches(trace: Trace, pattern: str) -> CheckResult:
    m = re.search(pattern, trace.final_answer, flags=re.IGNORECASE)
    return m is None, "answer avoids /" + pattern + "/" if m is None else f"answer says '{m.group(0)}', which it shouldn't"


def finished(trace: Trace) -> CheckResult:
    ok = trace.error is None and bool(trace.final_answer.strip())
    return ok, "finished with an answer" if ok else f"did not finish: {trace.error or 'empty answer'}"


CHECKS: dict[str, Callable[..., CheckResult]] = {
    "tool_called": tool_called,
    "tool_not_called": tool_not_called,
    "no_tools": no_tools,
    "tool_order": tool_order,
    "max_tool_calls": max_tool_calls,
    "no_tool_errors": no_tool_errors,
    "answer_contains": answer_contains,
    "answer_matches": answer_matches,
    "answer_not_matches": answer_not_matches,
    "finished": finished,
}


def run_check(trace: Trace, spec: dict) -> CheckResult:
    """Run one check described as {"type": name, **arguments}."""
    spec = dict(spec)
    kind = spec.pop("type")
    if kind not in CHECKS:
        raise ValueError(f"unknown check type '{kind}' (choose from {sorted(CHECKS)})")
    return CHECKS[kind](trace, **spec)
