# Data dictionary

All files are UTF-8 CSV with a header row.

## `literature.csv` (35 rows)

| Column | Description |
|:--|:--|
| `id` | Short identifier. |
| `name` | Short name used in tables and figures. |
| `title` | Title of the work. |
| `year` | Publication year. |
| `venue` | Publication venue. |
| `url` | Public link to the work. |
| `decisions` | Semicolon-separated decisions under which the survey's text discusses the work: generation, admission, allocation, state_update, recommendation, interactions. |
| `evidence` | Evidence reported in the survey for a cataloged method, when available. |

## `methods.csv` (18 rows)

| Column | Description |
|:--|:--|
| `id` | Identifier of the work that introduced the method. |
| `generation` | Rule for generation condition selection. |
| `admission` | Rule for candidate admission. |
| `allocation` | Rule for evaluation allocation. |
| `state_update` | Rule for search state update. |
| `recommendation` | Rule for final recommendation. |
| `study_method` | Method id in the empirical study; empty if the method was not run. |

## `deployments.csv` (469 rows)

| Column | Description |
|:--|:--|
| `deployment` | Identifier of one harness deployed on the test panel. |
| `kind` | run: the harness recommended by an optimizer run; start: a starting harness used as the paired control. |
| `stack` | Model stack: claude, gpt or qwen. |
| `benchmark` | appworld, scienceworld or tau2. |
| `method` | Optimizer (runs only). |
| `budget` | Budget cap level: low, medium or high (runs only). |
| `seed` | Optimizer seed (runs only). |
| `start` | Start group: common (the starting instruction shared by GEPA, OPRO, ProTeGi and PromptAgent) or the native start of miprov2, ace, shinkaevolve or meta-harness. For a run, the start it was optimized from; for a start row, the harness deployed. |
| `block` | Deployment block 1-5. A run is paired with the start deployment of its group in the same block. |

## `episodes.csv` (50,448 rows)

| Column | Description |
|:--|:--|
| `deployment` | Deployment identifier (deployments.csv). |
| `task` | Test task identifier of the benchmark. |
| `repetition` | Repetition index of the task (0-3 on tau2, 0 elsewhere). |
| `trial_seed` | Seed of the episode; paired episodes share it. |
| `status` | scored; deployment_failure (the deployed harness ended the episode without a benchmark score); or provider_refusal (the model provider refused a request in the episode). |
| `score` | Native benchmark score mapped to [0, 1]: binary success on AppWorld and tau2, the ScienceWorld score divided by 100 and floored at 0. Failed and refused episodes score 0. |

## `../derived/scores.csv` (469 rows)

Derived from `deployments.csv` and `episodes.csv`; one row per deployment.

| Column | Description |
|:--|:--|
| `deployment` | Identifier of one harness deployed on the test panel. |
| `kind` | run: the harness recommended by an optimizer run; start: a starting harness used as the paired control. |
| `stack` | Model stack: claude, gpt or qwen. |
| `benchmark` | appworld, scienceworld or tau2. |
| `method` | Optimizer (runs only). |
| `budget` | Budget cap level: low, medium or high (runs only). |
| `seed` | Optimizer seed (runs only). |
| `cap_usd` | Budget cap of the run in US dollars (runs only). |
| `start` | Start group: common (the starting instruction shared by GEPA, OPRO, ProTeGi and PromptAgent) or the native start of miprov2, ace, shinkaevolve or meta-harness. For a run, the start it was optimized from; for a start row, the harness deployed. |
| `block` | Deployment block 1-5. A run is paired with the start deployment of its group in the same block. |
| `episodes` | Number of test episodes. |
| `score` | Mean episode score, 0 to 1. |
| `start_score` | Mean score of the paired start deployment, 0 to 1 (runs only). |
| `gain` | Mean paired difference between run and start episodes, -1 to 1 (runs only). |
| `deployment_failures` | Number of deployment_failure episodes. |
| `provider_refusals` | Number of provider_refusal episodes. |
