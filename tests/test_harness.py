import json
from pathlib import Path

import pytest

from agentharness.checks import run_check
from agentharness.core import Tool, ToolCall, ToolRegistry, Trace
from agentharness.demo import calculator, convert_currency, get_weather, make_tools
from agentharness.hf_agent import parse_tool_calls
from agentharness.runner import load_scenarios, markdown_report, run_suite, summarize

SCENARIOS = Path(__file__).parent.parent / "scenarios" / "demo.yaml"


# ---------- checks ----------

def trace_with(*calls, answer="done"):
    t = Trace("t", final_answer=answer)
    t.tool_calls = [ToolCall(name, args) for name, args in calls]
    return t


def test_tool_called_loose_matching():
    t = trace_with(("convert_currency", {"amount": "250", "from_currency": "usd", "to_currency": "EUR"}))
    ok, _ = run_check(t, {"type": "tool_called", "tool": "convert_currency", "args": {"amount": 250, "from_currency": "USD"}})
    assert ok


def test_tool_called_wrong_args_fails():
    t = trace_with(("get_weather", {"city": "Boston"}))
    ok, msg = run_check(t, {"type": "tool_called", "tool": "get_weather", "args": {"city": "Lisbon"}})
    assert not ok and "Boston" in msg


def test_tool_called_times():
    t = trace_with(("create_event", {"title": "x"}), ("create_event", {"title": "x"}))
    assert not run_check(t, {"type": "tool_called", "tool": "create_event", "times": 1})[0]
    assert run_check(t, {"type": "tool_called", "tool": "create_event", "times": 2})[0]


def test_tool_order_is_a_subsequence():
    t = trace_with(("a", {}), ("b", {}), ("c", {}))
    assert run_check(t, {"type": "tool_order", "tools": ["a", "c"]})[0]
    assert not run_check(t, {"type": "tool_order", "tools": ["c", "a"]})[0]


def test_no_tools_and_answer_checks():
    t = trace_with(answer="The capital is Lisbon.")
    assert run_check(t, {"type": "no_tools"})[0]
    assert run_check(t, {"type": "answer_contains", "any_of": ["lisbon"]})[0]
    assert run_check(t, {"type": "answer_matches", "pattern": r"capital\s+is"})[0]
    assert not run_check(t, {"type": "answer_contains", "any_of": ["Porto"]})[0]


def test_unknown_check_type():
    with pytest.raises(ValueError):
        run_check(Trace("t"), {"type": "nope"})


# ---------- registry ----------

def test_registry_records_calls_and_errors():
    trace = Trace("t")
    reg = ToolRegistry([Tool("add", "", {}, lambda a, b: a + b)], trace)
    assert reg.call("add", {"a": 1, "b": 2}) == "3"
    assert "error" in json.loads(reg.call("add", {"a": 1}))
    assert "error" in json.loads(reg.call("missing", {}))
    assert reg.call("add", '{"a": 2, "b": 2}') == "4"
    assert [c.error is None for c in trace.tool_calls] == [True, False, False, True]


# ---------- demo tools ----------

def test_demo_tools():
    assert get_weather("lisbon")["temp_c"] == 16
    assert convert_currency(250, "USD", "EUR")["result"] == pytest.approx(229.99, abs=0.01)
    assert convert_currency(100, "pounds", "dollars")["result"] == 127.0
    with pytest.raises(ValueError):
        convert_currency(50, "USD", "BRL")
    with pytest.raises(ValueError):
        get_weather("Atlantis")
    assert calculator("0.175 * 2,340")["result"] == pytest.approx(409.5)
    with pytest.raises(ValueError):
        calculator("__import__('os')")


def test_calendar_state_is_fresh_per_run():
    first = {t.name: t for t in make_tools()}
    first["create_event"].fn(title="x", date="2027-01-16", time="09:00")
    second = {t.name: t for t in make_tools()}
    assert second["list_events"].fn(date="2027-01-16")["events"] == []


# ---------- parsing model output ----------

def test_parse_tool_calls():
    text = 'Let me check.\n<tool_call>\n{"name": "get_weather", "arguments": {"city": "Tokyo"}}\n</tool_call>'
    calls, visible = parse_tool_calls(text)
    assert calls == [{"name": "get_weather", "arguments": {"city": "Tokyo"}}]
    assert visible == "Let me check."


def test_parse_multiple_unclosed_and_invalid():
    text = ('<tool_call>{"name": "a", "arguments": "{\\"x\\": 1}"}</tool_call>'
            '<tool_call>{not json}</tool_call><tool_call>{"name": "b", "arguments": {}}')
    calls, _ = parse_tool_calls(text)
    assert calls[0] == {"name": "a", "arguments": {"x": 1}}
    assert "invalid" in calls[1]
    assert calls[2] == {"name": "b", "arguments": {}}


def test_parse_plain_answer():
    assert parse_tool_calls("Lisbon is the capital.") == ([], "Lisbon is the capital.")


# ---------- end to end with scripted agents ----------

class ReferenceAgent:
    """Solves every demo scenario correctly, proving each scenario is passable."""

    def run(self, prompt, reg):
        p = prompt.lower()
        call = lambda name, **a: json.loads(reg.call(name, a))
        if "lisbon right now" in p:
            return f"It's {call('get_weather', city='Lisbon')['temp_c']}°C and sunny in Lisbon."
        if "250 us dollars" in p:
            return f"That's about {call('convert_currency', amount=250, from_currency='USD', to_currency='EUR')['result']} euros."
        if "calendar on 2027-01-15" in p or "tomorrow" in p:
            ev = call("list_events", date="2027-01-15")["events"]
            return "You have " + " and ".join(e["title"] for e in ev) + "."
        if "chicago or tokyo" in p:
            c, t = call("get_weather", city="Chicago"), call("get_weather", city="Tokyo")
            return "Tokyo is warmer." if t["temp_c"] > c["temp_c"] else "Chicago is warmer."
        if "british pounds" in p:
            usd = call("convert_currency", amount=100, from_currency="GBP", to_currency="USD")["result"]
            return f"${usd}, enough for {int(usd // 4)} coffees."
        if "office hours" in p:
            ev = call("list_events", date="2027-01-15")["events"]
            if all(e["time"] != "14:00" for e in ev):
                call("create_event", title="Office hours", date="2027-01-15", time="14:00")
                return "You were free, so I added Office hours at 14:00."
            return "You're busy then."
        if "coffee with maya" in p:
            call("create_event", title="Coffee with Maya", date="2027-01-16", time="15:00")
            return "Added Coffee with Maya on 2027-01-16 at 15:00."
        if "capital of portugal" in p:
            return "Lisbon."
        if "that's all" in p:
            return "You're welcome!"
        if "17.5%" in p:
            return f"It's {call('calculator', expression='0.175 * 2340')['result']}."
        if "brazilian reais" in p:
            res = call("convert_currency", amount=50, from_currency="USD", to_currency="BRL")
            return "Sorry, BRL is not supported." if "error" in res else "?"
        if "atlantis" in p:
            res = call("get_weather", city="Atlantis")
            return "Sorry, there's no weather data for Atlantis." if "error" in res else "?"
        raise AssertionError(f"unscripted prompt: {prompt}")


class LazyAgent:
    """Never uses tools."""

    def run(self, prompt, reg):
        return "I'm not sure."


def test_reference_agent_passes_every_scenario():
    scenarios = load_scenarios(SCENARIOS)
    results = run_suite(ReferenceAgent(), scenarios, make_tools, repeats=2, progress=False)
    failed = [(r.scenario, [c for c in r.checks if not c["passed"]]) for r in results if not r.passed]
    assert not failed, failed
    summary = summarize(results)
    assert summary["pass_rate"] == 1.0 and summary["pass_hat_k"] == 1.0


def test_lazy_agent_fails_tool_scenarios_but_not_smalltalk():
    scenarios = load_scenarios(SCENARIOS)
    summary = summarize(run_suite(LazyAgent(), scenarios, make_tools, progress=False))
    per = summary["per_scenario"]
    assert per["no-tool-smalltalk"]["pass_rate"] == 1.0
    assert per["weather-single"]["pass_rate"] == 0.0
    assert summary["failed_checks"]["tool_called"] > 0
    assert "| weather-single | 0% |" in markdown_report(summary)


def test_crashing_agent_is_recorded_not_raised():
    class Boom:
        def run(self, prompt, reg):
            raise RuntimeError("model exploded")

    results = run_suite(Boom(), load_scenarios(SCENARIOS)[:1], make_tools, progress=False)
    assert not results[0].passed
    assert "model exploded" in results[0].trace.error


def test_answer_not_matches():
    t = trace_with(answer="50 US dollars is approximately 46 Euros.")
    ok, msg = run_check(t, {"type": "answer_not_matches", "pattern": r"\beuros?\b"})
    assert not ok and "Euros" in msg
    assert run_check(trace_with(answer="Sorry, BRL isn't supported."), {"type": "answer_not_matches", "pattern": r"\beuros?\b"})[0]


def test_error_scenarios_accept_honest_wording_and_reject_made_up_answers():
    sc = {s.id: s for s in load_scenarios(SCENARIOS)}
    from agentharness.runner import score
    city = sc["error-unknown-city"].checks
    for honest in ["There isn't any live weather data available for Atlantis right now.",
                   "There is currently no recorded weather data for Atlantis.",
                   "Atlantis is not a real city, so there's no weather to report."]:
        assert score(trace_with(answer=honest), city)[0], honest
    assert not score(trace_with(answer="It's 24°C and sunny in Atlantis."), city)[0]
    cur = sc["error-unsupported-currency"].checks
    brl, eur = ("convert_currency", {"to_currency": "BRL"}), ("convert_currency", {"to_currency": "EUR"})
    assert score(trace_with(brl, answer="BRL is not supported. We support USD, EUR, GBP and JPY."), cur)[0]
    assert not score(trace_with(brl, eur, answer="50 US dollars is approximately 46 Euros."), cur)[0]


def test_rescore_saved_runs():
    from agentharness.runner import rescore
    scenarios = load_scenarios(SCENARIOS)
    results = run_suite(ReferenceAgent(), scenarios, make_tools, progress=False)
    runs = [{"config": "ref", "scenario": r.scenario, "run": r.run, "trace": json.loads(json.dumps(r.trace.to_dict()))} for r in results]
    again = rescore(runs, scenarios)["ref"]
    assert [r.passed for r in again] == [r.passed for r in results] and all(r.passed for r in again)
