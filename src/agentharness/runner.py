"""Load scenarios, run an agent through them (several times each), and score the runs."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

from .checks import run_check
from .core import Tool, ToolRegistry, Trace


class Agent(Protocol):
    def run(self, prompt: str, registry: ToolRegistry) -> str:
        """Answer the prompt, calling tools through `registry`; return the final answer."""


@dataclass
class Scenario:
    id: str
    prompt: str
    checks: list[dict]
    tags: list[str] = field(default_factory=list)


@dataclass
class RunResult:
    scenario: str
    run: int
    passed: bool
    checks: list[dict]
    trace: Trace


def load_scenarios(path: str | Path) -> list[Scenario]:
    import yaml

    data = yaml.safe_load(Path(path).read_text())
    items = data["scenarios"] if isinstance(data, dict) else data
    scenarios = [Scenario(id=s["id"], prompt=s["prompt"], checks=s.get("checks", []), tags=s.get("tags", [])) for s in items]
    ids = [s.id for s in scenarios]
    if len(ids) != len(set(ids)):
        raise ValueError("scenario ids must be unique")
    return scenarios


def score(trace: Trace, checks: list[dict]) -> tuple[bool, list[dict]]:
    """Every scenario implicitly requires the agent to finish with an answer."""
    results = []
    for spec in [{"type": "finished"}, *checks]:
        ok, msg = run_check(trace, spec)
        results.append({"type": spec["type"], "passed": ok, "detail": msg})
    return all(r["passed"] for r in results), results


def run_scenario(agent: Agent, scenario: Scenario, make_tools: Callable[[], list[Tool]], repeats: int = 1) -> list[RunResult]:
    out = []
    for i in range(repeats):
        trace = Trace(scenario=scenario.id)
        registry = ToolRegistry(make_tools(), trace)  # fresh tool state for every run
        try:
            trace.final_answer = agent.run(scenario.prompt, registry) or ""
        except Exception as exc:
            trace.error = f"{type(exc).__name__}: {exc}"
        passed, checks = score(trace, scenario.checks)
        out.append(RunResult(scenario.id, i, passed, checks, trace))
    return out


def run_suite(agent: Agent, scenarios: list[Scenario], make_tools: Callable[[], list[Tool]], repeats: int = 1,
              progress: bool = True) -> list[RunResult]:
    results = []
    for n, s in enumerate(scenarios, 1):
        rs = run_scenario(agent, s, make_tools, repeats)
        results.extend(rs)
        if progress:
            print(f"[{n}/{len(scenarios)}] {s.id}: {sum(r.passed for r in rs)}/{len(rs)} passed")
    return results


def rescore(runs: list[dict], scenarios: list[Scenario]) -> dict[str, list[RunResult]]:
    """Re-check saved runs (as written by the notebook) against the current scenarios, without re-running the model.

    Returns {config: [RunResult, ...]}. Useful when a check turns out to be wrong.
    """
    from .core import ToolCall

    by_id = {s.id: s for s in scenarios}
    out: dict[str, list[RunResult]] = {}
    for r in runs:
        t = r["trace"]
        trace = Trace(scenario=t["scenario"], tool_calls=[ToolCall(**c) for c in t["tool_calls"]],
                      final_answer=t["final_answer"], steps=t["steps"], error=t["error"])
        passed, checks = score(trace, by_id[r["scenario"]].checks)
        out.setdefault(r["config"], []).append(RunResult(r["scenario"], r["run"], passed, checks, trace))
    return out


def summarize(results: list[RunResult]) -> dict:
    """Pass rate per scenario, plus pass^k: the share of scenarios that passed on EVERY repeat."""
    by_scenario: dict[str, list[RunResult]] = {}
    for r in results:
        by_scenario.setdefault(r.scenario, []).append(r)
    per = {
        sid: {
            "runs": len(rs),
            "pass_rate": sum(r.passed for r in rs) / len(rs),
            "pass_all": all(r.passed for r in rs),
            "mean_tool_calls": sum(len(r.trace.tool_calls) for r in rs) / len(rs),
        }
        for sid, rs in by_scenario.items()
    }
    failures: dict[str, int] = {}
    for r in results:
        for c in r.checks:
            if not c["passed"]:
                failures[c["type"]] = failures.get(c["type"], 0) + 1
    n = len(per) or 1
    return {
        "scenarios": len(per),
        "runs": len(results),
        "pass_rate": sum(r.passed for r in results) / (len(results) or 1),
        "pass_hat_k": sum(p["pass_all"] for p in per.values()) / n,
        "failed_checks": dict(sorted(failures.items(), key=lambda kv: -kv[1])),
        "per_scenario": per,
    }


def markdown_report(summary: dict, title: str = "Agent test report") -> str:
    lines = [
        f"## {title}",
        "",
        f"- Scenarios: {summary['scenarios']}, runs: {summary['runs']}",
        f"- Pass rate (all runs): **{summary['pass_rate']:.0%}**",
        f"- pass^k (scenarios passed on every run): **{summary['pass_hat_k']:.0%}**",
        "",
        "| Scenario | Pass rate | Passed every run | Avg tool calls |",
        "| --- | --- | --- | --- |",
    ]
    for sid, p in summary["per_scenario"].items():
        lines.append(f"| {sid} | {p['pass_rate']:.0%} | {'yes' if p['pass_all'] else 'no'} | {p['mean_tool_calls']:.1f} |")
    if summary["failed_checks"]:
        lines += ["", "Most common failed checks: " + ", ".join(f"{k} ({v})" for k, v in summary["failed_checks"].items())]
    return "\n".join(lines)
