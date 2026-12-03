"""ACE playbook updates.

The curator accepts ADD operations for the allowed playbook sections and applies
them regardless of the episode score.
"""

import json

from .playbook import (  # noqa: F401  (re-exported for callers/tests)
    apply_curator_operations,
    extract_json_from_text,
    get_next_global_id,
    get_playbook_stats,
)

# Section names accepted by the AppWorld curator.
ALLOWED_SECTIONS = {
    "strategies_and_hard_rules",
    "apis_to_use_for_specific_information",
    "useful_code_snippets_and_templates",
    "common_mistakes_and_correct_strategies",
    "problem_solving_heuristics_and_workflows",
    "verification_checklist",
    "troubleshooting_and_pitfalls",
    "others",
}


def normalize_section(section):
    return str(section).strip().lower().replace(" ", "_").replace("&", "and").rstrip(":")


def apply_curator_response(playbook, next_global_id, curator_response):
    """Return (playbook, next_global_id, record). On any validation failure the playbook is unchanged,
    as upstream ("Skipping curator operation ... continue with existing playbook")."""
    record = {"status": None, "operations_proposed": None, "operations_applied": [], "skipped_disallowed": [],
              "error": None, "next_global_id_before": next_global_id}
    operations_info = extract_json_from_text(curator_response, "operations")
    try:
        if not operations_info:
            raise ValueError("Failed to extract valid JSON from curator response")
        if "reasoning" not in operations_info:
            raise ValueError("JSON missing required 'reasoning' field")
        if "operations" not in operations_info:
            raise ValueError("JSON missing required 'operations' field")
        if not isinstance(operations_info["reasoning"], str):
            raise ValueError("'reasoning' field must be a string")
        if not isinstance(operations_info["operations"], list):
            raise ValueError("'operations' field must be a list")
        record["operations_proposed"] = operations_info["operations"]
        filtered_ops = []
        for i, op in enumerate(operations_info["operations"]):
            if not isinstance(op, dict):
                raise ValueError(f"Operation {i} must be a dictionary")
            if "type" not in op:
                raise ValueError(f"Operation {i} missing required 'type' field")
            if op["type"] != "ADD":
                raise ValueError(f"Operation {i} has invalid type '{op['type']}'. Only 'ADD' operations are supported in this file")
            missing_fields = {"type", "section", "content"} - set(op.keys())
            if missing_fields:
                raise ValueError(f"ADD operation {i} missing fields: {list(missing_fields)}")
            if normalize_section(op.get("section", "")) not in ALLOWED_SECTIONS:
                record["skipped_disallowed"].append({"index": i, "section": op.get("section")})
                continue
            filtered_ops.append(op)
        new_playbook, new_next_id = apply_curator_operations(playbook, filtered_ops, next_global_id)
        record.update(status="applied", operations_applied=filtered_ops, next_global_id_after=new_next_id)
        return new_playbook, new_next_id, record
    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
        record.update(status="skipped_invalid_json", error=f"{type(e).__name__}: {e}",
                      next_global_id_after=next_global_id)
    except Exception as e:  # upstream: "Curator operation failed ... continuing training"
        record.update(status="skipped_operation_error", error=f"{type(e).__name__}: {e}",
                      next_global_id_after=next_global_id)
    return playbook, next_global_id, record
