from pathlib import Path
import hashlib
import numpy as np
from opro.optimization import opt_utils
from opro.evaluation import eval_utils
NATIVE_INSTRUCTION_TO_FILENAME = eval_utils.instruction_to_filename


def instruction_to_filename_utf8(instruction, md5_hashing=True):
    if md5_hashing:
        return hashlib.md5(instruction.encode("utf-8")).hexdigest()
    return NATIVE_INSTRUCTION_TO_FILENAME(instruction, md5_hashing=False)

def install(scorer, train_records):
    eval_utils.evaluate_single_instruction = scorer.evaluate_single_instruction
    eval_utils.instruction_to_filename = instruction_to_filename_utf8

    def load_search_tasks(task_name, base_dir, qa_format=True):
        return [dict(r) for r in train_records]

    eval_utils.load_bbh_task_data = load_search_tasks

def nominate(old_instructions_and_scores):
    """Return the last entry in OPRO's stable ascending sort."""
    return sorted(old_instructions_and_scores, key=lambda x: x[1])[-1]

def build_evolution_kwargs(*, train_records, scorer, optimizer_caller, save_folder, num_search_steps,
                           num_generated_instructions_in_each_step, scorer_llm_dict, optimizer_llm_dict,
                           old_instruction_score_threshold=0.0):
    result_folder = Path(save_folder) / "result_by_instruction"
    result_folder.mkdir(parents=True, exist_ok=False)
    return {
        "num_search_steps": num_search_steps,                        # native 200
        "old_instruction_score_threshold": old_instruction_score_threshold,
        "scorer_llm_dict": scorer_llm_dict, "optimizer_llm_dict": optimizer_llm_dict,
        "extract_final_answer_by_prompting_again": False, "include_qa": False, "evaluate_in_parallel": False,
        "tasks_all": ["held_in_search"], "train_ratio": 1.0, "eval_ratio": 0.0, "test_ratio": 0.0,
        "train_index": np.arange(len(train_records)), "eval_index": np.array([], dtype=int),
        "dataset_name": "bbh", "task_name": "held_in_search", "num_examples": len(train_records),
        "root_data_folder_path": None,
        "optimizer_llm_temperature": optimizer_llm_dict["temperature"],   # native 1.0; not sendable on Opus 5.5
        "initial_instructions": ["Let's solve the problem."],             # native default seed
        "multiple_choice_tasks": set(), "raw_data": [dict(r) for r in train_records],
        "call_scorer_server_func": scorer.call_server_func, "call_optimizer_server_func": optimizer_caller,
        "instruction_pos": "Q_end", "prediction_treat_as_number": False, "prediction_treat_as_bool": False,
        "result_by_instruction_folder": str(result_folder), "few_shot_qa_pairs": True, "num_score_buckets": 100,
        "max_num_instructions": 20, "meta_prompt_type": "both_instructions_and_exemplars",
        "meta_prompt_instructions_before_exemplars": True, "few_shot_selection_criteria": "random",
        "optimizer_llm_name": "gpt-4",
        "num_generated_instructions_in_each_step": num_generated_instructions_in_each_step,   # native 8
        "evaluate_generated_ins_on_few_shot": False,
        # Sampling without replacement requires at least k search tasks.
        "num_few_shot_questions_for_instruction_refinement": min(3, len(train_records)),
        "evaluate_old_ins_on_few_shot": False, "eval_interval": 3, "save_folder": str(save_folder), "verbose": False,
    }
