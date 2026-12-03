# Data summary

## Deployments and episodes

| Stack | Benchmark | Budgets | Runs | Starts | Episodes |
|:--|:--|:--|--:|--:|--:|
| Claude | AppWorld | low, medium, high | 88 | 25 | 13,560 |
| Claude | ScienceWorld | low, medium, high | 88 | 25 | 13,560 |
| Claude | τ²-bench | low, medium, high | 88 | 25 | 10,848 |
| GPT-5.6 | τ²-bench | medium | 40 | 25 | 6,240 |
| Qwen3 | τ²-bench | medium | 40 | 25 | 6,240 |

## Design

| Benchmark | Test episodes per deployment | Low cap | Medium cap | High cap |
|:--|--:|--:|--:|--:|
| AppWorld | 120 | $20 | $40 | $80 |
| ScienceWorld | 120 | $20 | $40 | $80 |
| τ²-bench | 96 | $80 | $160 | $320 |

Optimizer seeds are 101, 202 and 303 at the low and high caps and 101 to 505 at the medium cap. Every run also had a 24-hour limit. Block k holds the run with seed 101k and one deployment of each starting harness.

## Failures and refusals

| Stack | Benchmark | Deployments | Episodes | Failed episodes | Refused episodes |
|:--|:--|--:|--:|--:|--:|
| Claude | AppWorld | 113 | 13,560 | 0 | 50 |
| Claude | ScienceWorld | 113 | 13,560 | 0 | 0 |
| Claude | τ²-bench | 113 | 10,848 | 2 | 0 |
| GPT-5.6 | τ²-bench | 65 | 6,240 | 7 | 0 |
| Qwen3 | τ²-bench | 65 | 6,240 | 0 | 0 |
| **All** |  | **469** | **50,448** | **9** | **50** |

Deployments with at least one failed or refused episode:

| Deployment | Failed episodes | Refused episodes |
|:--|--:|--:|
| claude-appworld-start-common-b5 | 0 | 1 |
| claude-appworld-start-miprov2-b4 | 0 | 1 |
| claude-appworld-start-shinkaevolve-b5 | 0 | 1 |
| claude-appworld-start-meta-harness-b1 | 0 | 1 |
| claude-appworld-start-meta-harness-b4 | 0 | 1 |
| claude-appworld-gepa-low-202 | 0 | 1 |
| claude-appworld-gepa-medium-303 | 0 | 1 |
| claude-appworld-gepa-medium-404 | 0 | 1 |
| claude-appworld-opro-low-101 | 0 | 2 |
| claude-appworld-opro-low-202 | 0 | 1 |
| claude-appworld-opro-medium-101 | 0 | 1 |
| claude-appworld-opro-medium-202 | 0 | 1 |
| claude-appworld-opro-medium-404 | 0 | 1 |
| claude-appworld-opro-high-101 | 0 | 4 |
| claude-appworld-opro-high-202 | 0 | 1 |
| claude-appworld-opro-high-303 | 0 | 3 |
| claude-appworld-protegi-low-303 | 0 | 1 |
| claude-appworld-protegi-medium-303 | 0 | 1 |
| claude-appworld-protegi-medium-505 | 0 | 1 |
| claude-appworld-protegi-high-303 | 0 | 2 |
| claude-appworld-promptagent-low-202 | 0 | 1 |
| claude-appworld-promptagent-medium-101 | 0 | 1 |
| claude-appworld-promptagent-medium-303 | 0 | 3 |
| claude-appworld-promptagent-high-303 | 0 | 2 |
| claude-appworld-shinkaevolve-low-202 | 0 | 1 |
| claude-appworld-shinkaevolve-medium-202 | 0 | 5 |
| claude-appworld-shinkaevolve-medium-404 | 0 | 1 |
| claude-appworld-shinkaevolve-medium-505 | 0 | 1 |
| claude-appworld-shinkaevolve-high-202 | 0 | 2 |
| claude-appworld-meta-harness-low-101 | 0 | 3 |
| claude-appworld-meta-harness-low-202 | 0 | 2 |
| claude-appworld-meta-harness-high-303 | 0 | 1 |
| claude-tau2-gepa-low-303 | 1 | 0 |
| claude-tau2-promptagent-medium-505 | 1 | 0 |
| gpt-tau2-start-miprov2-b3 | 1 | 0 |
| gpt-tau2-promptagent-medium-303 | 2 | 0 |
| gpt-tau2-miprov2-medium-303 | 4 | 0 |
