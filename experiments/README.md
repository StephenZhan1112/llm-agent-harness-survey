# Experimental implementation

These files are edited excerpts of the search, evaluation and selection code used in the study. They keep each stack’s handling of proposals, model responses and episode failures. The excerpts omit run management and use imports for this layout.

The study changes a prompt, a DSPy predictor, a playbook or an executable harness. Each adapter couples its native optimizer to benchmark episodes. The method settings list the runs to which they apply. The search, working and selection task IDs are in [panels](configs/panels/).

| Methods | Model stacks | Benchmarks | Search adapter |
| --- | --- | --- | --- |
| GEPA, OPRO, ProTeGi, PromptAgent | All three | All study panels¹ | [Prompt controllers](methods/prompt/controllers.py) |
| MIPROv2 | All three | All study panels¹ | [DSPy controller](methods/prompt/controllers.py) and [decision adapters](methods/prompt/dspy/) |
| ACE | All three | All study panels¹ | [Playbook updates](methods/code/native_ace.py) |
| ShinkaEvolve | All three | All study panels¹ | [Evolution and selection](methods/code/native_shinka.py) |
| Meta-Harness | All three | All study panels¹ | [Candidate generation, evaluation and frontier](methods/code/meta_harness.py) |

¹ Claude covers [AppWorld](benchmarks/appworld/), [ScienceWorld](benchmarks/scienceworld/) and [τ²-bench](benchmarks/tau2/). GPT-5.6 and Qwen3 cover τ²-bench at the medium cap. Claude uses Haiku 5.5 as executor, Sonnet 5.5 as telecom user simulator and Opus 5.5 as optimizer. GPT-5.6 uses Luna as executor and user simulator and Sol as optimizer. Qwen3 uses Qwen3-Next-80B in thinking mode as executor and optimizer and Qwen3-32B as user simulator. ShinkaEvolve also samples a second optimizer model. Meta-Harness uses Claude Code with Claude, Codex with GPT-5.6 and Qwen Code with Qwen3.

Read the settings for a scored run using the identifier in the results table.

```python
from experiments.settings import load_settings

run = load_settings("claude-scienceworld-gepa-medium-101")
print(run["cap_usd"], run["options"]["reflection_minibatch_size"])
```

Four AppWorld MIPROv2 runs have a null decision-adapter field because their exact adapter source is unavailable. Their test scores and native settings are included.

To reuse a search adapter, supply the native optimizer and the benchmark's isolated episode runner and model callbacks. Meta-Harness also takes the stack's restricted coding-agent callback. [Benchmark interfaces and starting harnesses](benchmarks/) · [Method settings](configs/) · [Upstream licenses](licenses/)
