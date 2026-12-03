"""Native OpenEvolve and Shinka evaluator entries, sandbox execution via hook."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import uuid

if __package__:
    from .context import Context, write_json
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from experiments.methods.code.context import Context, write_json


def evaluate_record(program_path, stage=3, config_path=None):
    ctx = Context(config_path or os.environ["CODE_METHOD_CONFIG"])
    count = len(ctx.panel)
    end = count if stage == 3 else max(1, math.ceil(count * (0.25 if stage == 1 else 0.5)))
    return ctx.evaluate(program_path, tasks=ctx.panel[:end], stage=stage,
                        label=f"native_{uuid.uuid4().hex}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--program_path", required=True)
    parser.add_argument("--results_dir", required=True)
    parser.add_argument("--run_config", required=True)
    args = parser.parse_args()
    result = evaluate_record(args.program_path, config_path=args.run_config)
    output = Path(args.results_dir)
    write_json(output / "metrics.json", {"combined_score": result["score"],
        "public": {"official_score": result.get("official_score", result["score"])},
        "text_feedback": json.dumps(result.get("feedback", result.get("per_task", [])))})
    # Shinka excludes invalid programs from its archive and parent sampling;
    # correctness is deployment validity, not task success or a positive score.
    invalid = next((row for row in result.get("per_task", [])
                    if row.get("status") == "invalid_candidate"
                    or row.get("score_basis") == "invalid_deployment_program"), None)
    error = None
    if invalid is not None:
        diagnostic = invalid.get("invalid_candidate") or {}
        error = (f"{diagnostic.get('type') or 'InvalidDeploymentProgram'}: "
                 f"{diagnostic.get('message') or 'Explicitly invalid deployment program'}")[:1024]
    write_json(output / "correct.json", {"correct": invalid is None, "error": error})


if __name__ == "__main__":
    main()
