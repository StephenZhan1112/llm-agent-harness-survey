"""Trusted official scorer, run as a separate process after the worker world is closed.

Usage: APPWORLD_ROOT=<scorer_root> python -I -B score.py <task_id> <experiment_name> <private_report.json>
Calls appworld.evaluator.evaluate_task on the saved episode outputs. The full tracker (requirement
text, failures) goes only to <private_report.json>; stdout carries numeric fields only.
"""

import json
import os
import sys


def main() -> int:
    task_id, experiment_name, private_path = sys.argv[1], sys.argv[2], sys.argv[3]
    proto = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)

    import appworld
    from appworld.evaluator import evaluate_task

    tracker = evaluate_task(task_id=task_id, experiment_name=experiment_name)
    summary = {
        "task_id": task_id,
        "experiment_name": experiment_name,
        "success": bool(tracker.success),
        "pass_count": tracker.pass_count,
        "fail_count": tracker.fail_count,
        "num_tests": tracker.num_tests,
        "scorer": "appworld.evaluator.evaluate_task",
        "appworld_version": appworld.__version__,
    }
    with open(private_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "difficulty": tracker.difficulty, "tracker": tracker.to_dict()}, f, indent=1)
    proto.write(json.dumps(summary) + "\n")
    proto.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
