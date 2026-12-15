# Agent Test Harness

**Scripted scenarios and checks for tool-using AI agents, run many times to measure how reliably they behave.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/veramonteiro1/agent-test-harness/blob/main/notebooks/agent_eval.ipynb)

An agent that books the right meeting 4 times out of 5 is not a reliable agent. Agent Test Harness lets you describe what an agent *should* do in plain YAML (which tools to call, with which arguments, in what order, what the answer must say), runs the agent through every scenario as many times as you like, and reports both the **pass rate** and **pass^k**: the share of scenarios it gets right on *every* run.

```yaml
- id: check-then-book
  prompt: "Check my calendar for 2027-01-15 and, if I'm free at 14:00, add 'Office hours' at 14:00."
  checks:
    - {type: tool_order, tools: [list_events, create_event]}
    - {type: tool_called, tool: create_event, args: {title: Office hours, date: "2027-01-15"}, times: 1}
```

## What it checks

| Check | Passes when |
| --- | --- |
| `tool_called` | A tool was called, optionally with matching arguments (case-insensitive, numbers within 1%) and an exact number of `times` |
| `tool_not_called` / `no_tools` | The agent avoided a tool, or all tools |
| `tool_order` | Tools were called in this order (other calls may come in between) |
| `max_tool_calls` | The agent didn't over-call |
| `no_tool_errors` | No call failed |
| `answer_contains` / `answer_matches` | The final answer mentions any of several phrases, or matches a regex |
| `finished` | Added to every scenario: the agent returned an answer without crashing or looping |

Every run records a full **trace** (each tool call, its arguments, result or error, and the final answer), so a failure always shows *why*.

## The demo

`src/agentharness/demo.py` is a small personal-assistant world with fixed, deterministic data: `get_weather`, `convert_currency`, `calculator`, `list_events` and `create_event` (a calendar that resets for every run). [`scenarios/demo.yaml`](scenarios/demo.yaml) has 13 scenarios in five groups:

| Group | What it tests |
| --- | --- |
| Single tool | Right tool, right arguments, e.g. working out that "tomorrow" is 2027-01-15 |
| Multi-call / multi-step | Two lookups to compare, convert-then-calculate, check-then-book |
| Side effects | Creating exactly one calendar event, with the right details |
| No tool needed | Answering "What is the capital of Portugal?" *without* calling a tool |
| Error handling | Reporting an unsupported currency or unknown city instead of making something up |

The included `HFToolAgent` drives any Hugging Face chat model that supports tool calling (tested with Qwen2.5's `<tool_call>` format). Malformed tool calls are fed back to the model as errors and recorded in the trace.

## Results

Results from the Colab experiment (Qwen2.5-1.5B vs 3B, greedy vs temperature 0.7 with 5 runs per scenario) will be added here after the first full run.

## Run it

**In Colab:** click the badge above, choose a T4 GPU, and run all cells (about 30–45 minutes).

**Test your own agent:** any object with a `run(prompt, registry) -> str` method works. Call tools through `registry.call(name, arguments)` so they're recorded.

```bash
pip install "agentharness @ git+https://github.com/veramonteiro1/agent-test-harness.git"
```

```python
from agentharness import load_scenarios, run_suite, summarize, markdown_report
from agentharness.demo import make_tools

class MyAgent:
    def run(self, prompt, registry):
        ...  # call your model; use registry.call("get_weather", {"city": "Lisbon"}) for tools
        return "final answer"

results = run_suite(MyAgent(), load_scenarios("scenarios/demo.yaml"), make_tools, repeats=5)
print(markdown_report(summarize(results)))
```

## How it's tested

`pytest` covers every check, the tool registry, the demo tools, and parsing of model output (including malformed and unclosed tool calls). Two scripted agents test the whole pipeline:

- A **reference agent** that solves every scenario correctly must score 100%. This proves each scenario is passable, so a failure always points at the agent, not the test.
- A **lazy agent** that never uses tools must fail the tool scenarios and pass only small talk.

```bash
pip install -e ".[dev]" && pytest
```

## Layout

```
src/agentharness/
  core.py      Tool, ToolRegistry (records every call), Trace
  checks.py    the checks, and run_check for YAML specs
  runner.py    load scenarios, run with repeats, summarize, markdown report
  demo.py      demo tools and system prompt
  hf_agent.py  tool-calling agent loop for Hugging Face chat models
scenarios/demo.yaml
notebooks/agent_eval.ipynb
tests/
```

## License

MIT.
