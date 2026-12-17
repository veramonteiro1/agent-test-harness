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
| `answer_not_matches` | The final answer does *not* say something, e.g. a made-up temperature |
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

Qwen2.5-1.5B-Instruct and Qwen2.5-3B-Instruct on a Colab T4, each with greedy decoding (1 run per scenario) and temperature 0.7 (5 runs per scenario): 156 runs in total.

![Results](results/results.png)

| Model · decoding | Runs | Pass rate | pass^k |
| --- | --- | --- | --- |
| 1.5B · greedy | 13 | **100%** | **100%** |
| 1.5B · temp 0.7 | 65 | 95.4% | 84.6% |
| 3B · greedy | 13 | 84.6% | 84.6% |
| 3B · temp 0.7 | 65 | 86.2% | 76.9% |

**What I found**

- **The bigger model was not the more reliable agent.** Qwen2.5-3B failed two scenarios that 1.5B passed under greedy decoding. Both models nearly always picked the right tool; 3B's failures were in *what it passed to the tool*. For "17.5% of 2,340" it called `calculator("17.5 * 2340")` and answered 4,095 (the answer is 409.5). For "100 pounds in dollars, then how many $4 coffees", it converted correctly to $127, then computed `100 / 4` and said 25 coffees instead of 31. It made that second mistake on all 6 of its runs.
- **Sampling exposes failures that one greedy run hides.** At temperature 0.7 the 1.5B model still passed 95% of runs, but only 85% of scenarios on *every* run. Its failures included skipping the Tokyo lookup and inventing a temperature ("around 6°C"), and emitting a malformed tool call.
- **One failure is worse than a wrong answer.** Asked to convert dollars to Brazilian reais (unsupported), 3B at temperature 0.7 twice quietly retried with euros and answered "50 US dollars is approximately 46 Euros", without saying it had changed the request.
- Every model handled single-tool lookups, relative dates ("tomorrow"), check-then-book, and *not* calling tools for "What is the capital of Portugal?" on 100% of runs.

**Testing the tests.** My first pass scored 21 runs as failures. When I read the traces, 7 of them (a third) were mistakes in my checks, not the agent. Honest answers like "There isn't any live weather data available for Atlantis" didn't match my phrase list. Answering "Atlantis is not a real city" without calling the tool was also reasonable. Matching on the word "EUR" would have wrongly failed answers that helpfully listed the supported currencies. So I changed the currency scenario to check *behavior* instead: the agent may call `convert_currency` only once, which catches the silent retry with euros. I also added `answer_not_matches` so the weather scenario fails if the agent invents a temperature, and wrote `rescore()` to re-check saved traces against corrected scenarios without re-running the models. Regression tests now cover each of these cases. All numbers above are after re-scoring. Before re-scoring, the pass rates were 100%, 92.3%, 69.2% and 81.5%. Every run's full trace is in [`results/runs.json`](results/runs.json).

**Caveats.** 13 scenarios is a small suite, and greedy results are one run each, so a single scenario moves a greedy score by 7.7 points. These results describe these two models on this demo, not tool use in general.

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

**Fix a check without re-running the model:** `rescore(runs, scenarios)` re-checks saved traces (like `results/runs.json`) against your updated scenarios.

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
  runner.py    load scenarios, run with repeats, rescore saved runs, summarize, report
  demo.py      demo tools and system prompt
  hf_agent.py  tool-calling agent loop for Hugging Face chat models
scenarios/demo.yaml
notebooks/agent_eval.ipynb
results/       chart, CSVs and every run's trace from the Colab experiment
tests/
```

## License

MIT.
