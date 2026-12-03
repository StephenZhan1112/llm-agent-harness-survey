# Method evidence

| Method | Published | In study | Evidence noted in the survey |
|:--|:--|:--|:--|
| [ACE](https://iclr.cc/virtual/2026/poster/10008343) | ICLR 2026 | yes |  |
| [ADAS](https://openreview.net/forum?id=t9U3LW7JVX) | ICLR 2025 |  | Uses test accuracy to select ARC agents for transfer. |
| [BOPRO](https://proceedings.iclr.cc/paper_files/paper/2025/hash/a79237d6c47feef24c1df723cb41f674-Abstract-Conference.html) | ICLR 2025 |  |  |
| [DGM](https://iclr.cc/virtual/2026/poster/10007327) | ICLR 2026 |  | Sampling parents with weights that favor high scores and few children outperformed always branching from the best agent. The archive outperformed a single latest-agent lineage. That comparison changed both retention and parent choice. The adaptive meta-agent also outperformed a fixed one. |
| [FunSearch](https://doi.org/10.1038/s41586-023-06924-6) | Nature 2024 |  | FunSearch used many more evaluations than the scaffold and harness studies. |
| [GEPA](https://iclr.cc/virtual/2026/oral/10009494) | ICLR 2026 | yes | Choosing parents from the per-instance Pareto front outperformed choosing the single best candidate at the same rollout budget. A four-best beam did no better than the single best. |
| [HbBoPs](https://proceedings.mlr.press/v267/schneider25b.html) | ICML 2025 |  | Ablation: Hyperband with random admission reduces validation error relative to full-fidelity BO with the same structured deep-kernel GP by 47%/11% at half/full budget; GP-EI admission, a further 21%/31%. |
| [HGM](https://arxiv.org/abs/2510.21614) | ICLR 2026 |  |  |
| [InstructZero](https://proceedings.mlr.press/v235/chen24e.html) | ICML 2024 |  |  |
| [LLAMBO](https://proceedings.iclr.cc/paper_files/paper/2024/hash/84b8d9fcb4e262fcd429544697e1e720-Abstract-Conference.html) | ICLR 2024 |  | Includes a separate surrogate-calibration study. |
| [Meta-Harness](https://openreview.net/forum?id=tmbOUyFx3R) | COLM 2026 | yes | Online-classification ablation: adding access to raw execution traces raised the median candidate score from 34.6 to 50.0; Terminal-Bench example reports results on the search set. |
| [MIPRO](https://aclanthology.org/2024.emnlp-main.525/) | EMNLP 2024 | yes | With candidates generated in advance, choosing demonstration sets with TPE and minibatch scoring gave small gains over random search. |
| [OPRO](https://arxiv.org/abs/2309.03409) | ICLR 2024 | yes |  |
| [PromptAgent](https://proceedings.iclr.cc/paper_files/paper/2024/hash/686a3f32067838c8dbb68da6e9e3cf69-Abstract-Conference.html) | ICLR 2024 | yes |  |
| [ProTeGi](https://aclanthology.org/2023.emnlp-main.494/) | EMNLP 2023 | yes |  |
| [ShinkaEvolve](https://iclr.cc/virtual/2026/poster/10007692) | ICLR 2026 | yes |  |
| [ToSFiT](https://arxiv.org/abs/2510.13328) | ICLR 2026 |  |  |
| [TRIPLE (SH/CR)](https://arxiv.org/abs/2402.09723) | NeurIPS 2024 |  | GPT-3.5, 30-prompt pools, 12 of 47 tasks (pools neither too easy nor too hard): improves over uniform allocation by about 12–15% at five evaluations per prompt, little difference at 30. |
