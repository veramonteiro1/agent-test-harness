"""Tools, a recording tool registry, and the trace of one agent run."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Callable


@dataclass
class Tool:
    """A function the agent may call, described with a JSON schema."""

    name: str
    description: str
    parameters: dict
    fn: Callable[..., Any]

    def schema(self) -> dict:
        """OpenAI / Hugging Face style function schema."""
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": self.parameters},
        }


@dataclass
class ToolCall:
    name: str
    arguments: dict
    result: Any = None
    error: str | None = None


@dataclass
class Trace:
    """Everything that happened in one run of one scenario."""

    scenario: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    final_answer: str = ""
    steps: int = 0
    error: str | None = None  # the agent itself crashed or ran out of steps

    def tool_names(self) -> list[str]:
        return [c.name for c in self.tool_calls]

    def to_dict(self) -> dict:
        return asdict(self)


class ToolRegistry:
    """Runs tool calls for the agent and records every one of them in a Trace."""

    def __init__(self, tools: list[Tool], trace: Trace):
        self.tools = {t.name: t for t in tools}
        self.trace = trace

    def schemas(self) -> list[dict]:
        return [t.schema() for t in self.tools.values()]

    def call(self, name: str, arguments: dict | str | None) -> str:
        """Execute a call and return the result as a string for the model."""
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError:
                arguments = {"_raw": arguments}
        arguments = arguments or {}
        call = ToolCall(name=name, arguments=arguments)
        self.trace.tool_calls.append(call)

        tool = self.tools.get(name)
        if tool is None:
            call.error = f"unknown tool '{name}'"
            return json.dumps({"error": call.error})
        try:
            call.result = tool.fn(**arguments)
        except Exception as exc:  # the agent passed bad arguments, or the tool refused
            call.error = f"{type(exc).__name__}: {exc}"
            return json.dumps({"error": call.error})
        return json.dumps(call.result) if not isinstance(call.result, str) else call.result
