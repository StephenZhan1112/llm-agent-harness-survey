# Adaptive Search Control for LLM-Driven Optimization

**A survey and empirical comparison on agent harnesses**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/search-decisions-dark.svg">
  <img src="figures/search-decisions-light.svg" width="850" alt="Figure 1. Five decisions in adaptive search. Updated state can inform all five decisions. An admitted candidate can receive further evaluation without regeneration.">
</picture>

Updated search state can inform all five decisions in Figure 1. [Paper figure (PDF)](figures/source/search-decisions.pdf)

An optimizer can change what it proposes, what it evaluates and what it returns as evidence accumulates. The survey describes these choices through five decisions. The study follows eight optimizers from their starting harnesses to independent test deployments.

| Surveyed methods | Works in the literature map | Benchmarks | Optimizer runs | Test episodes |
| ---: | ---: | ---: | ---: | ---: |
| **18** | **35** | **3** | **344** | **50,448** |

## Five search decisions

<!-- BEGIN decisions -->
| Decision | What the optimizer does | Works |
|:--|:--|--:|
| Generation condition selection | Chooses parents, context and the generator for the next proposal. | [14](derived/literature.md#generation-condition-selection) |
| Candidate admission | Chooses which candidates receive initial or further evaluation. | [8](derived/literature.md#candidate-admission) |
| Evaluation allocation | Chooses the number of tasks or repetitions, or the evaluation fidelity, for each admitted candidate. | [11](derived/literature.md#evaluation-allocation) |
| Search state update | Chooses what to retain, discard or update. | [11](derived/literature.md#search-state-update) |
| Final recommendation | Chooses the candidate or candidate set delivered at termination. | [13](derived/literature.md#final-recommendation) |
<!-- END decisions -->

## Method catalog

<details>
<summary>Compare the five decision rules for all 18 methods</summary>

<!-- BEGIN methods -->
| Method | Generation | Admission | Allocation | State update | Recommendation |
|:--|:--|:--|:--|:--|:--|
| [ACE](https://iclr.cc/virtual/2026/poster/10008343) | Playbook, task trajectories and reflection | Use playbook on subsequent tasks | Task feedback; optional passes | Merge curated bullet deltas | Evolved playbook |
| [ADAS](https://openreview.net/forum?id=t9U3LW7JVX) | Archive-conditioned design and reflection | Evaluate reflected proposal | Fixed validation set and repetitions | Append agent and metrics | Final agent archive |
| [BOPRO](https://proceedings.iclr.cc/paper_files/paper/2025/hash/a79237d6c47feef24c1df723cb41f674-Abstract-Conference.html) | BO-guided history retrieval for LLM context | Evaluate generated solutions | Fixed task evaluator | Add solutions and scores; update GP | Best observed solution |
| [DGM](https://iclr.cc/virtual/2026/poster/10007327) | Score/child-count parents; diagnostics | Initial offspring evaluation | Gates expand task coverage | Archive functional agents | Agent archive |
| [FunSearch](https://doi.org/10.1038/s41586-023-06924-6) | Score-biased island clusters; shorter programs | Evaluate sampled programs | Fixed user-specified inputs | Valid programs and scores; reset weak islands | Best-scoring stored programs |
| [GEPA](https://iclr.cc/virtual/2026/oral/10009494) | Pareto parent; trace-guided edits | Minibatch gain admits full evaluation | Minibatch, then full selection set | Admitted children, scores and ancestry | Highest mean on selection set |
| [HbBoPs](https://proceedings.mlr.press/v267/schneider25b.html) | Fixed pool; structural embeddings | GP-EI; top-ranked promotion | Hyperband; nested task subsets | Fidelity-specific data; GP refit | Lowest full-validation error |
| [HGM](https://arxiv.org/abs/2510.21614) | Clade-based Thompson parent; self-modification | Agents with tasks remaining | Node-level Thompson draws; widening | Tree; node/clade success and failure counts | Highest posterior utility percentile |
| [InstructZero](https://proceedings.mlr.press/v235/chen24e.html) | GP-EI soft prompt; fixed decoder/exemplars | Evaluate decoded instruction | Fixed validation set | Refit instruction-coupled GP | Best validation instruction |
| [LLAMBO](https://proceedings.iclr.cc/paper_files/paper/2024/hash/84b8d9fcb4e262fcd429544697e1e720-Abstract-Conference.html) | Scored history; target objective | EI from LLM predictions | One objective query per selected point | Append point and observed value | Best observed point |
| [Meta-Harness](https://openreview.net/forum?id=tmbOUyFx3R) | Agent chooses code, scores and traces | Validity check | Search-set evaluation | Keep harnesses, feedback and Pareto frontier | Pareto frontier |
| [MIPRO](https://aclanthology.org/2024.emnlp-main.525/) | Grounded instructions; bootstrapped demos | TPE selects module combinations | Training minibatches; periodic full set | Update TPE with program scores | Best fully evaluated program |
| [OPRO](https://arxiv.org/abs/2309.03409) | Top instructions with scores; task examples | Evaluate generated instructions | Fixed training sample | Append scores; top instructions in context | Highest training-score instructions |
| [PromptAgent](https://proceedings.iclr.cc/paper_files/paper/2024/hash/686a3f32067838c8dbb68da6e9e3cf69-Abstract-Conference.html) | UCT-selected node; errors and ancestor prompts | Evaluate generated children | Fixed held-out reward set | Retain tree; update visits and values | Highest-reward node on highest-mean path |
| [ProTeGi](https://aclanthology.org/2023.emnlp-main.494/) | Beam prompts; error critiques and edits | Successors enter bandit selection | UCB, UCB-E or elimination allocates examples | Update scores; retain next beam | Best-scoring prompt in final beam |
| [ShinkaEvolve](https://iclr.cc/virtual/2026/poster/10007692) | Island parents; inspirations; UCB LLM choice | Validity and novelty filters | Task-specific evaluator | Update elite islands and LLM bandit | Best observed program |
| [ToSFiT](https://arxiv.org/abs/2510.13328) | Samples from GP-guided LLM policy | Evaluate first samples of final batch | One reward query per admitted sample | Update GP and fine-tune policy | Highest observed reward |
| [TRIPLE (SH/CR)](https://arxiv.org/abs/2402.09723) | Fixed prompt pool | All active prompts eligible | SH: equal phase pulls; CR: least-pulled arm | Update means; eliminate arms | SH survivor; CR highest-mean survivor |
<!-- END methods -->

</details>

The catalog includes methods for optimizing prompts, programs and agent harnesses. Eight methods also appear in the empirical study. [Evidence from the method papers](derived/methods.md)

## Literature map

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/literature-dark.svg">
  <img src="figures/literature-light.svg" width="920" alt="Coverage of 35 works. Generation, admission, allocation, state update and recommendation cover 14, 8, 11, 11 and 13 works. Three works discuss interactions.">
</picture>

A work can appear under several decisions. The map includes works discussed in the survey text under each decision and its interactions. [Papers and links by decision](derived/literature.md)

## What the study found

The study compares eight methods on AppWorld, ScienceWorld and τ²-bench. Each run searches on development tasks and returns one harness for independent testing. Final scores measure delivered quality. Paired gains compare each run with a separate deployment of its own starting harness in the same block. GEPA, OPRO, ProTeGi and PromptAgent share a start. The other four methods use their native starts.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/budgets-dark.svg">
  <img src="figures/budgets-light.svg" width="920" alt="Mean delivered scores at three Claude budget caps. ShinkaEvolve rises on ScienceWorld. MIPROv2 falls on τ²-bench.">
</picture>

**A higher cap did not consistently improve the returned harness.** With Claude, all eight methods gained on average on ScienceWorld and τ²-bench at every cap. OPRO's medium-cap gains were the smallest, at 1.8 and 2.7 points. ShinkaEvolve's ScienceWorld score rose from 69.2 to 82.7 as the cap increased. MIPROv2's τ²-bench scores fell from 93.8 to 88.5 to 85.8. Across the three benchmarks its low-to-high change ranged from −8.0 to −1.4 points.

**More iterations could leave the candidate pool nearly unchanged.** GEPA skips reflection when the parent solves its minibatch. On τ²-bench with Claude, raising the cap took GEPA from 140 iterations and 9 candidates to 740 iterations and 18 candidates. On ScienceWorld, where graded feedback rarely marked a minibatch as solved, most iterations produced a new candidate. On τ²-bench the lower-scoring GPT-5.6 and Qwen3 starts prompted GEPA to propose more often. Few Qwen3 proposals passed its improvement gate. PromptAgent reached all 21 tree nodes in 30 of 33 Claude runs. The other three reached 17.

**The selection tasks determined which improvements search could recognize.** On AppWorld, 20 of 29 below-start runs returned their start unchanged. In a separate comparison, 20 GEPA and PromptAgent runs returned their common start, which already solved all 12 selection tasks. Their paired test gains ranged from −6.7 to +5.8 points. The challenge half of the test panel required apps absent from the search and selection splits. In one medium-cap MIPROv2 run, later minibatch observations reversed the ranking at the time or budget stop. The returned combination had scored 10/12 on the full selection panel and the incumbent 11/12.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/stacks-dark.svg">
  <img src="figures/stacks-light.svg" width="920" alt="Paired gains for eight methods on τ²-bench at the $160 cap. Five Qwen3 means fall below zero. OPRO gains less than ACE with Claude and more with GPT-5.6.">
</picture>

**Changing the model stack changed the ordering.** At the $160 τ²-bench cap, every GPT-5.6 method except ACE gained at least 28.1 points on average. With Qwen3, OPRO and ProTeGi gained 1.9 points and MIPROv2 gained 0.8 from a 39.8-point start. The other five means were negative. Twenty of 40 Qwen3 runs finished below their start, spanning all eight methods. Only OPRO did so with Claude and only ACE with GPT-5.6. Model roles, starting quality and prices differ across stacks.

<details>
<summary>Study panels, budgets and recommendation rules</summary>

| Benchmark | Search tasks | Working subset | Selection tasks | Test episodes per deployment | Budget caps |
| --- | ---: | ---: | ---: | --- | --- |
| AppWorld | 60 | 12 | 12 | 60 normal and 60 challenge tasks | $20 / $40 / $80 |
| ScienceWorld | 120 | 30 | 30 | 120 new variations of 30 task types | $20 / $40 / $80 |
| τ²-bench | 30 | 12 | 12 | 24 telecom tasks with four repetitions each | $80 / $160 / $320 |

Claude runs used three seeds at the low and high caps and five at the medium cap. Each run had 24 hours. GPT-5.6 and Qwen3 each repeated the medium-cap telecom comparison with five seeds per method.

GEPA chooses the highest full-selection mean, averaged across task types on ScienceWorld. MIPROv2 uses eight-task minibatches and periodic full selection, returning the full-selection incumbent on completion. At a stop it ranks fully evaluated combinations by their latest per-task scores. PromptAgent returns the highest-reward node on the highest-mean path, or the best evaluated selection node at a stop.

OPRO shortlists its top two search candidates and the start. ProTeGi shortlists the top three final-beam prompts, adding the start if fewer remain. ShinkaEvolve shortlists three distinct programs. Each returns the best selection score on its shortlist. ACE returns the last completed playbook. Meta-Harness returns the highest mean over two trials per search task. GEPA and Meta-Harness favor earlier candidates on ties. PromptAgent favors shallower nodes.

</details>

The 344 recommended harnesses and 125 starting-harness deployments account for all 50,448 episodes. Nine deployment failures and 50 provider refusals score zero and remain in the means. [Full results and variation across seeds](derived/results.md) · [Study design and episode counts](derived/summary.md)

## Use the data

Read the delivered scores and paired gains for a single comparison. Values in the CSV are on a 0 to 1 scale.

```python
import csv

with open("derived/scores.csv", newline="") as stream:
    rows = list(csv.DictReader(stream))

for run in rows:
    if (run["method"], run["stack"], run["benchmark"], run["budget"]) == (
        "gepa", "claude", "tau2", "medium"
    ):
        print(run["seed"], float(run["score"]), float(run["gain"]))
```

## Repository layout

| Location | Contents |
| --- | --- |
| [data](data/README.md) | Literature, method rules, deployments and episode scores |
| [derived](derived/results.md) | Study tables, paired scores and literature lists |
| [figures](figures/) | The survey diagram and study figures in light and dark colors |
| [experiments](experiments/README.md) | Method adapters, benchmark interfaces and study settings |
| [harness_survey.py](harness_survey.py) | Data loading and regeneration of the tables and figures |
| [survey_figures.py](survey_figures.py) | Draws the figures from the survey and study data |
| [tests](tests/) | Checks the data, study settings and generated files |

## License

The companion uses the [MIT License](LICENSE). [Upstream licenses](experiments/licenses/) cover their respective code.
