"""Pinned native algorithms with domain adapters and externally metered calls."""
from __future__ import annotations
import json
import copy
import random
import sys
import types

from .runtime import instruction_artifact, is_budget_stop, write_json, escape_native_handlers, OptimizerCallRefused


def gepa(ctx, profile):
    ctx.native_v_selection = True
    import gepa as native
    from gepa.core.adapter import EvaluationBatch
    from gepa.strategies.eval_policy import FullEvaluationPolicy

    class DeclaredMetricPolicy(FullEvaluationPolicy):
        def get_valset_score(self, program_idx, state):
            scores = state.prog_candidate_val_subscores[program_idx]
            return ctx.aggregate({ctx.selection[int(i)]: value for i, value in scores.items()}, "V") if scores else float("-inf")

        def get_best_program(self, state):
            return max(range(len(state.prog_candidate_val_subscores)),
                       key=lambda i: (self.get_valset_score(i, state), len(state.prog_candidate_val_subscores[i])))

    class Adapter:
        propose_new_texts = None

        def evaluate(self, batch, candidate, capture_traces=False):
            outputs, scores, traces = [], [], []
            artifact = instruction_artifact(candidate["instruction"])
            rows = ctx.evaluate_many(artifact, [item["task_id"] for item in batch], [item["phase"] for item in batch])
            for item, row in zip(batch, rows):
                outputs.append({"episode_id": row.get("episode_id"), "score": row["score"]})
                scores.append(row["score"])
                traces.append({"task": ctx.task(item["task_id"]), "score": row["score"],
                               "trajectory": row.get("trajectory", [])})
            return EvaluationBatch(outputs=outputs, scores=scores,
                                   trajectories=traces if capture_traces else None)

        def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
            rows = [{"Inputs": {"task": row["task"]},
                     "Generated Outputs": row["trajectory"],
                     "Feedback": f"Official normalized task reward: {row['score']}"}
                    for row in eval_batch.trajectories]
            return {key: rows for key in components_to_update}

    def stop(*args, **kwargs):
        try:
            ctx.check_budget()
            return False
        except BaseException as exc:
            if is_budget_stop(exc):
                ctx.note_budget_stop(exc, where="gepa_stop_callback")
                return True
            raise

    result = native.optimize(seed_candidate={"instruction": ctx.seed_artifact["text"]},
        trainset=[{"task_id": t, "phase": "S"} for t in ctx.search],
        valset=[{"task_id": t, "phase": "V"} for t in ctx.selection],
        adapter=Adapter(), reflection_lm=lambda prompt: ctx.text(prompt, "gepa_reflection"),
        run_dir=str(ctx.run_dir / "native_gepa"), stop_callbacks=[stop],
        val_evaluation_policy=DeclaredMetricPolicy(), **profile)
    # GEPAResult.best_idx uses an unweighted convenience property even with a
    # custom EvaluationPolicy. Retain the declared policy's actual objective.
    weighted = [ctx.aggregate({ctx.selection[int(i)]: v for i, v in row.items()}, "V")
                for row in result.val_subscores]
    chosen = max(range(len(weighted)), key=lambda i: weighted[i])
    details = {"best_idx": chosen, "native_unweighted_best_idx": result.best_idx, "candidates": result.candidates,
               "parents": result.parents, "val_aggregate_scores": result.val_aggregate_scores,
               "declared_validation_scores": weighted,
               "total_metric_calls": result.total_metric_calls,
               "selection": "native best_candidate"}
    return instruction_artifact(result.candidates[chosen]["instruction"]), details, True


def mipro(ctx, profile):
    ctx.native_v_selection = True
    import dspy
    import optuna
    from importlib import import_module
    bridge = ctx.request["decision_adapter"]
    if bridge not in {"structured", "scienceworld_text", "tool_decisions", "typed_decisions"}:
        raise ValueError("A retained DSPy decision adapter is required")
    dspy_bridge = import_module(f".dspy.{bridge}", __package__)
    make_lm, make_program, predictor_artifact = dspy_bridge.make_lm, dspy_bridge.make_program, dspy_bridge.predictor_artifact

    executor_gateway_lm = ctx.hooks.executor_lm()
    executor = make_lm(executor_gateway_lm, dspy)
    # Proposer calls run outside any benchmark episode; a failed metered call must
    # not be absorbed by the grounded proposer's broad handlers.
    proposer = make_lm(ctx.hooks.optimizer_lm("mipro_proposer"), dspy, escape_call_failures=True, on_refusal=ctx.note_optimizer_call_refused)
    # Native bootstrap uses the same model and
    # decoding as deployment. Only its accounting purpose differs; this is not
    # a strong-teacher distillation variant.
    teacher_gateway_lm = copy.copy(executor_gateway_lm)
    teacher_gateway_lm.settings = dict(executor_gateway_lm.settings,
                                      role="mipro_bootstrap_teacher")
    teacher_gateway_lm.role = "mipro_bootstrap_teacher"
    teacher_gateway_lm.records = []
    teacher = make_lm(teacher_gateway_lm, dspy)
    dspy.configure(lm=executor)
    program = make_program(ctx, dspy, executor_gateway_lm)
    ctx.seed_artifact = predictor_artifact(program.act)
    ctx.register(ctx.seed_artifact)
    examples = lambda ids: [dspy.Example(task_id=ctx.alias_for_task[t], task=ctx.task(t)).with_inputs("task_id", "task") for t in ids]
    training_ids = ctx.request.get("working_search_task_ids") or ctx.search
    if not set(training_ids) <= set(ctx.search):
        raise ValueError("MIPRO working panel must be a subset of S")

    @escape_native_handlers
    def metric(example, prediction, trace=None):
        # Actual successful episode traces enter native demo pools. Numeric
        # reward remains available for all completed episodes during selection.
        if trace is not None:
            return bool(prediction.success)
        task_id = ctx.task_aliases[example.task_id]
        phase = "S" if task_id in ctx.search else "V"
        return ctx.metric_contribution(task_id, prediction.score, phase)

    init_keys = {"auto", "num_candidates", "max_bootstrapped_demos", "max_labeled_demos",
                 "num_threads", "seed"}
    init = {k: v for k, v in profile.items() if k in init_keys}
    compile_options = {k: v for k, v in profile.items() if k not in init_keys}
    studies = []
    create = optuna.create_study

    def instrumented_create(*args, **kwargs):
        study = create(*args, **kwargs)
        studies.append(study)
        return study

    exhausted = []

    def stop_when_exhausted(full_evaluation):
        import inspect
        signature = inspect.signature(full_evaluation)

        def evaluate_or_stop(*args, **kwargs):
            call = signature.bind(*args, **kwargs).arguments
            evaluated, sampled = call["fully_evaled_param_combos"], call["param_score_dict"]
            # Pinned get_program_with_highest_avg_score raises ValueError exactly when every
            # sampled combination is already fully evaluated (teleprompt/utils.py:140). Test
            # that precondition; never catch ValueError (DecisionFormatError is one too).
            if any(key not in evaluated for key in sampled):
                return full_evaluation(*args, **kwargs)
            call["study"].stop()
            instructions, demos = call["instruction_candidates"], call["demo_candidates"]
            space = 1
            for i in range(len(instructions)):
                space *= len(instructions[i]) * (len(demos[i]) if demos else 1)
            exhausted.append({"trial": call["trial_num"] + 1, "adjusted_num_trials": call["adjusted_num_trials"],
                              "full_evaluations": len(evaluated), "combinations": len(sampled),
                              "search_space": space})
            ctx.event("native_search_space_exhausted", **exhausted[-1])
            # Minibatch trials never change best_program; the current trial still completes.
            return call["best_score"], call["best_program"], call["total_eval_calls"]
        return evaluate_or_stop

    from dspy.propose.grounded_proposer import GroundedProposer
    from dspy.teleprompt.utils import get_signature
    propose_slot = GroundedProposer.propose_instruction_for_predictor

    def keep_original_instruction(*args, **kwargs):
        # the native instruction proposal has no handler for a failed call. A slot whose
        # call the provider still declined keeps the predictor's original instruction (the
        # text MIPROv2 also forces into slot 0). Program, module and data-summary calls are
        # absorbed by DSPy itself, which turns that awareness off.
        try:
            return propose_slot(*args, **kwargs)
        except OptimizerCallRefused:
            import inspect
            call = inspect.signature(propose_slot).bind(*args, **kwargs).arguments
            ctx.event("mipro_instruction_slot_refused", pred_i=call["pred_i"])
            return get_signature(call["predictor"]).instructions

    optuna.create_study = instrumented_create
    GroundedProposer.propose_instruction_for_predictor = keep_original_instruction
    try:
        optimizer = dspy.MIPROv2(metric=metric, prompt_model=proposer, task_model=executor,
                                 teacher_settings={"lm": teacher}, track_stats=True,
                                 max_errors=1, log_dir=str(ctx.run_dir / "native_mipro"), **init)
        optimizer._perform_full_evaluation = stop_when_exhausted(optimizer._perform_full_evaluation)
        result = optimizer.compile(program, trainset=examples(training_ids),
                                   valset=examples(ctx.selection), **compile_options)
        result.save(str(ctx.run_dir / "native_returned_program.json"))
    finally:
        optuna.create_study = create
        GroundedProposer.propose_instruction_for_predictor = propose_slot
        trials = [{"number": t.number, "state": str(t.state), "value": t.value, "params": t.params}
                  for study in studies for t in study.trials]
        write_json(ctx.run_dir / "OPTUNA_TRIALS.json", trials)
    artifact = predictor_artifact(result.act)
    details = {"native_returned_score": getattr(result, "score", None), "trials": trials,
               "returned_demo_count": len(artifact["demonstrations"]),
               "real_demos_enabled": True, "zero_demo_result_possible_if_no_successful_bootstrap": True,
               "bootstrap_teacher_policy": "fixed_executor_not_strong_teacher_distillation",
               "decision_format_policy": "episode_outcome_under_benchmark_invalid_decision_rule_v2",
               "selection": "native MIPROv2 returned program"}
    if exhausted:
        details["search_space_exhausted"] = True
    return artifact, details, True


def opro(ctx, profile):
    import pandas as pd
    from . import opro_bridge as b
    ids = list(ctx.request.get("working_search_task_ids") or ctx.search)
    if not set(ids) <= set(ctx.search) or len(ids) > int(ctx.request.get("max_opro_working_tasks", 30)):
        raise ValueError("Supply the predeclared metadata-balanced OPRO working panel of at most30 S tasks")
    records = [{"task_id": t, "input": ctx.task(t),
                "target": "Official task evaluator supplies a scalar score; reference answer is unavailable."}
               for t in ids]

    class Scorer:
        def call_server_func(self, *args, **kwargs):
            raise AssertionError("OPRO uses the trusted whole-episode scorer")

        def evaluate_single_instruction(self, data, instruction, eval_index_all, *args, **kwargs):
            columns = ["index_in_raw_dataset", "raw_prompt", "raw_answer", "parsed_answer", "true_answer", "accuracy"]
            rows = []
            indices = [int(index) for index in eval_index_all]
            evaluations = ctx.evaluate_many(instruction_artifact(instruction),
                [data[index]["task_id"] for index in indices], ["S"] * len(indices))
            for index, row in zip(indices, evaluations):
                index = int(index)
                task = data[index]
                rows.append([index, task["task_id"], "trusted official score", row["score"],
                             task["target"], row["score"]])
            frame = pd.DataFrame(rows, columns=columns)
            frame["accuracy"] = frame["accuracy"].astype(float)
            return frame.set_index("index_in_raw_dataset")

    scorer = Scorer()
    b.install(scorer, records)
    # Pinned OPRO rejects >500-character proposals. State its existing admission
    # rule explicitly to the proposer; do not truncate or change native filters.
    def caller(input_text, temperature=None):
        try:
            return [ctx.text(input_text +
                "\nMandatory native candidate format: one instruction inside <INS> and </INS>. "
                "Aim for 250-350 characters to stay safely below the native hard limit of 500 characters. "
                "Use at most 60 words; no long checklist.", "opro_proposer")]
        except OptimizerCallRefused:
            # this decode adds no instruction. Never [""]: OPRO would evaluate it.
            ctx.event("optimizer_step_no_candidate", method="OPRO", role="opro_proposer")
            return []
    settings = b.build_evolution_kwargs(train_records=records, scorer=scorer, optimizer_caller=caller,
        save_folder=ctx.run_dir / "native_opro", num_search_steps=profile["num_search_steps"],
        num_generated_instructions_in_each_step=profile["num_generated_instructions_in_each_step"],
        scorer_llm_dict={"model": "fixed_executor_policy", "temperature": 1.0, "batch_size": 1, "num_servers": 1},
        optimizer_llm_dict={"model": "shared_optimizer_default", "temperature": 1.0, "batch_size": 1})
    settings.update(initial_instructions=[ctx.seed_artifact["text"]],
                    max_num_instructions=profile["max_num_instructions"],
                    num_few_shot_questions_for_instruction_refinement=profile["few_shot_questions"])
    b.opt_utils.run_evolution(**settings)
    import pickle
    # File is produced by the trusted pinned controller in this new run, not by
    # candidate code. Candidate artifacts are instruction strings only.
    data = pickle.loads((ctx.run_dir / "native_opro/results_dict.pkl").read_bytes())
    history = data["old_instructions_and_scores"]
    chosen = b.nominate(history)
    return instruction_artifact(chosen[0]), {"history": history, "chosen": chosen}, False


def protegi(ctx, profile):
    import numpy as np
    from .protegi_native import load
    b = load(ctx.request["protegi_source"])
    random.seed(ctx.seed)
    np.random.seed(ctx.seed)
    cache = {}

    def deployable(prompt):
        return prompt[len("# Task\n"):] if prompt.startswith("# Task\n") else prompt

    def episode(example, prompt):
        key = (example["id"], prompt)
        if key not in cache:
            cache[key] = ctx.evaluate(instruction_artifact(deployable(prompt)), example["id"], "S")
        return cache[key]

    class Predictor:
        def inference(self, example, prompt):
            return episode(example, prompt)["score"]

    class Task:
        def evaluate(self, predictor, prompt, examples):
            missing = [ex for ex in examples if (ex["id"], prompt) not in cache]
            if missing:
                records = ctx.evaluate_many(instruction_artifact(deployable(prompt)),
                    [ex["id"] for ex in missing], ["S"] * len(missing))
                cache.update({(ex["id"], prompt): row for ex, row in zip(missing, records)})
            rows = [episode(ex, prompt) for ex in examples]
            texts = [str(ex["text"]) + "\nObservable trajectory:\n" + json.dumps(row.get("trajectory", []))
                     for ex, row in zip(examples, rows)]
            return float(np.mean([r["score"] for r in rows])), texts, [1.0] * len(rows), [r["score"] for r in rows]

        def stringify_prediction(self, value):
            return "official normalized reward=" + str(value)

    class OfficialCachedScorer:
        def __call__(self, predictor, prompts, data, agg="mean", max_threads=1):
            for prompt in prompts:
                missing = [ex for ex in data if (ex["id"], prompt) not in cache]
                if missing:
                    rows = ctx.evaluate_many(instruction_artifact(deployable(prompt)),
                        [ex["id"] for ex in missing], ["S"] * len(missing))
                    cache.update({(ex["id"], prompt): row for ex, row in zip(missing, rows)})
            return [float(np.mean([predictor.inference(ex, prompt) for ex in data])) for prompt in prompts]

    def proposal_text(prompt, role):
        # a call the provider still declined contributes no text, so that gradient,
        # rewrite or paraphrase yields no candidate (no tagged part is parsed; the empty
        # variant is dropped) and the native expansion continues.
        try:
            return ctx.text(prompt, role)
        except OptimizerCallRefused:
            ctx.event("optimizer_step_no_candidate", method="PROTEGI", role=role)
            return ""

    class DomainProTeGi(b.optimizers.ProTeGi):
        def _get_gradients(self, prompt, error_string, num_feedbacks=5, n=1):
            text = (f"Improve reusable instructions for an interactive {ctx.benchmark} task agent.\n"
                    f"Current instruction:\n{prompt}\nObserved failures:\n{error_string}\n"
                    f"Give {num_feedbacks} concise reasons for failure, each wrapped in <START> and <END>.")
            return [part for _ in range(n) for part in self.parse_tagged_text(
                    proposal_text(text, "protegi_gradient"), "<START>", "<END>")]

        def apply_gradient(self, prompt, error_str, feedback_str, steps_per_gradient, n=1):
            text = (f"Rewrite reusable instructions for {ctx.benchmark}.\nCurrent:\n{prompt}\n"
                    f"Observed failures:\n{error_str}\nFeedback:\n{feedback_str}\n"
                    f"Produce {steps_per_gradient} alternatives, each wrapped in <START> and <END>.")
            return [part for _ in range(n) for part in self.parse_tagged_text(
                    proposal_text(text, "protegi_rewrite"), "<START>", "<END>")]

        def generate_synonyms(self, prompt_section, n=3):
            variants = [proposal_text("Generate a variation preserving the meaning. Return only the instruction.\n" +
                                      prompt_section, "protegi_paraphrase") for _ in range(n)]
            return [variant for variant in variants if variant.strip()]

    options = dict(profile)
    optimizer = DomainProTeGi(options, b.evaluators.UCBBanditEvaluator(options), OfficialCachedScorer(), max_threads=1)
    examples = [{"id": t, "text": ctx.task(t), "label": 1.0} for t in ctx.search]
    beam = ["# Task\n" + ctx.seed_artifact["text"]]
    ctx.nomination_candidates = [ctx.seed_artifact]
    history = []
    for iteration in range(options["rounds"]):
        ctx.check_budget()
        expanded = optimizer.expand_candidates(beam, Task(), Predictor(), examples)
        scores = optimizer.score_candidates(expanded, Task(), Predictor(), examples)
        ranked = sorted(zip(scores, expanded), reverse=True)
        beam = [prompt for score, prompt in ranked[:options["beam_size"]]]
        ctx.nomination_candidates = [instruction_artifact(deployable(p)) for p in beam]
        history.append({"round": iteration, "ranked": ranked, "beam": beam})
        ctx.event("protegi_beam", **history[-1])
        write_json(ctx.run_dir / "native_protegi_history.json", history)
    return instruction_artifact(deployable(beam[0])), {"history": history}, False


def promptagent(ctx, profile):
    ctx.native_v_selection = True
    import numpy as np
    import torch
    from . import promptagent_native as b
    native = b.load_native(ctx.request["promptagent_source"])
    native.mcts.MCTSNode.reset_id()
    random.seed(ctx.seed)
    np.random.seed(ctx.seed)
    torch.manual_seed(ctx.seed)
    scores_by_response = {}
    public_labels = {ctx.alias_for_task[t] + ": " + str(ctx.task(t)): t for t in ctx.search + ctx.selection}
    label_for_task = {t: label for label, t in public_labels.items()}

    class EpisodeInput(str):
        def __new__(cls, task_id, instruction):
            obj = super().__new__(cls, ctx.task(task_id))
            obj.task_id, obj.instruction = task_id, instruction
            return obj

    class Task(native.base_task.BaseTask):
        def load_task_dataset(self, data_dir):
            make = lambda ids: [{"question": label_for_task[t], "answer": "SOLVED"} for t in ids]
            return {"train": make(ctx.search), "eval": make(ctx.selection), "test": []}

        def get_split_task_dataset(self, origin_dataset, **kwargs):
            return origin_dataset

        def build_forward_prompts_completion(self, questions, cur_propmt):
            return [EpisodeInput(public_labels[t], cur_propmt) for t in questions]

        def clean_labels(self, labels):
            return list(labels)

        def clean_response(self, response):
            return float(scores_by_response[response])

        def cal_correct(self, preds, labels, data_type="str"):
            return [int(float(p) >= 1.0) for p in preds]

        def cal_metric(self, preds, labels, questions=None):
            if questions:
                values = {public_labels[q]: float(p) for q, p in zip(questions, preds)}
                phase = "S" if next(iter(values)) in ctx.search else "V"
                return ctx.aggregate(values, phase)
            return float(np.mean([float(p) for p in preds]))

    class BaseModel:
        def __init__(self, **kwargs):
            self.batch_forward_func = self.batch_forward

        def batch_forward(self, prompts):
            responses = []
            if not prompts:
                return responses
            if len({p.instruction for p in prompts}) != 1:
                raise ValueError("Native PromptAgent batch unexpectedly spans candidate instructions")
            rows = ctx.evaluate_many(instruction_artifact(prompts[0].instruction), [p.task_id for p in prompts])
            for prompt, row in zip(prompts, rows):
                # V does not carry traces; S feedback contains observations only.
                response = json.dumps({"episode_id": row.get("episode_id"),
                                       "trajectory": row.get("trajectory", []),
                                       "official_normalized_reward": row["score"]})
                scores_by_response[response] = row["score"]
                responses.append(response)
            return responses

    class OptimModel:
        def __init__(self, **kwargs):
            pass

        def generate(self, prompt):
            return ctx.text(prompt, "promptagent_gradient_or_rewrite")

    module = types.ModuleType("tasks.formal_harness_task")
    module.CustomTask = Task
    sys.modules[module.__name__] = module
    setattr(native.tasks_pkg, "formal_harness_task", module)
    native.lm.LANGUAGE_MODELS["formal_episode"] = BaseModel
    native.lm.LANGUAGE_MODELS["formal_optimizer"] = OptimModel
    world_keys = {"num_new_prompts", "train_batch_size", "eval_batch_size", "test_batch_size"}
    settings = {k: v for k, v in profile.items() if k not in world_keys}
    world = {k: v for k, v in profile.items() if k in world_keys}
    agent = native.agent.BaseAgent(task_name="formal_harness_task", search_algo="mcts", print_log=True,
        log_dir=str(ctx.run_dir / "native_promptagent"), init_prompt=ctx.seed_artifact["text"],
        task_setting={"train_size": None, "eval_size": len(ctx.selection), "test_size": 0,
                      "data_dir": "trusted-SV-manifests", "seed": ctx.seed, "post_instruction": False},
        base_model_setting={"model_type": "formal_episode", "model_name": "fixed_executor_policy"},
        optim_model_setting={"model_type": "formal_optimizer", "model_name": "shared_optimizer_default"},
        search_setting=settings, world_model_setting={"train_shuffle": True, **world})
    gradient_step = agent.world_model._gradient_descent_step

    def declinable_gradient_step(node, batch):
        # a gradient or rewrite call the provider still declined yields zero children
        # for this step; native MCTS handles a childless expansion.
        try:
            return gradient_step(node=node, batch=batch)
        except OptimizerCallRefused as exc:
            ctx.event("optimizer_step_no_candidate", method="PROMPTAGENT", role="promptagent_gradient_or_rewrite")
            return [], {"optimized_prompts": [], "refused_role": exc.role}
    agent.world_model._gradient_descent_step = declinable_gradient_step
    try:
        _, result = agent.run()
    finally:
        write_json(ctx.run_dir / "NATIVE_TREE.json", b.tree_snapshot(agent.search_algo.nodes))
    chosen = result["best_reward_path_selected_node"][0]
    return instruction_artifact(chosen.prompt), {"selected_node": chosen.id,
        "selected_reward": float(chosen.reward), "tree": b.tree_snapshot(agent.search_algo.nodes),
        "selection": "native best_reward_path_selected_node"}, True


CONTROLLERS = {"GEPA": gepa, "MIPRO": mipro, "OPRO": opro,
               "PROTEGI": protegi, "PROMPTAGENT": promptagent}
