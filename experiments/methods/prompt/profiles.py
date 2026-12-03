"""Compact native schedules; standardized budget is the treatment.

Search ceilings are identical across cost settings, not an additional dose.
The shared gateway stops a run at its budget. MIPRO still bootstraps real
decision traces and runs native TPE. PromptAgent retains native UCT, depth-two
rollout and backup: two error batches times two prompts gives up to four
children per expansion. Its beam_width is compatibility metadata, not an MCTS
branching control (the pinned native MCTS ignores that keyword).
"""
from copy import deepcopy

METHODS = ("GEPA", "MIPRO", "OPRO", "PROTEGI", "PROMPTAGENT")
SETTINGS = ("E_LOW", "E_MED", "E_HIGH", "S_MED")


def native_profile(method, setting, seed, search_size, selection_size, overrides=None):
    if method not in METHODS or setting not in SETTINGS:
        raise ValueError("Unknown prompt method/setting")
    if search_size < 2 or selection_size < 1:
        raise ValueError("Distinct nonempty search and selection panels required")
    configs = {
        "GEPA": dict(candidate_selection_strategy="pareto", frontier_type="instance",
                     use_merge=True, max_merge_invocations=10,
                     skip_perfect_score=True, perfect_score=1.0,
                     reflection_minibatch_size=min(4, search_size), seed=seed,
                     max_metric_calls=1_000_000, acceptance_criterion="strict_improvement",
                     cache_evaluation=False, display_progress_bar=False, raise_on_exception=True),
        "MIPRO": dict(auto=None, num_candidates=4,
                      max_bootstrapped_demos=4, max_labeled_demos=0,
                      num_threads=1, seed=seed, num_trials=96,
                      minibatch=True, minibatch_size=min(8, selection_size),
                      minibatch_full_eval_steps=5, program_aware_proposer=True,
                      data_aware_proposer=True, fewshot_aware_proposer=True,
                      tip_aware_proposer=True),
        "OPRO": dict(num_search_steps=108,
                     num_generated_instructions_in_each_step=8,
                     max_num_instructions=20, few_shot_questions=min(3, search_size)),
        "PROTEGI": dict(c=2.0, beam_size=4, rounds=32,
                        n_gradients=2, gradients_per_error=2, steps_per_gradient=2,
                        mc_samples_per_step=2, minibatch_size=min(8, search_size),
                        errors_per_gradient=4, max_expansion_factor=8,
                        reject_on_errors=False, eval_rounds=12,
                        eval_prompts_per_round=2, samples_per_eval=min(4, search_size),
                        evaluator="ucb", scorer="official_task_reward", max_threads=1,
                        eval_budget=96, random_seed=seed),
        "PROMPTAGENT": dict(iteration_num=108,
                            expand_width=2, depth_limit=2, min_depth=1,
                            w_exp=2.5, beam_width=2, num_new_prompts=2,
                            train_batch_size=min(4, search_size), eval_batch_size=min(4, selection_size),
                            test_batch_size=1),
    }
    config = deepcopy(configs[method])
    config.update(overrides or {})
    if method == "MIPRO" and (config["max_bootstrapped_demos"] < 1 or config["num_trials"] <= 10):
        raise ValueError("Full MIPRO requires actual bootstrap capacity and post-startup TPE trials")
    if method == "PROMPTAGENT" and (config["expand_width"] < 2 or config["depth_limit"] < 2):
        raise ValueError("Full PromptAgent requires branching and lookahead")
    return config
