"""Dispatch an admitted AppWorld episode and score its final state."""
import ast
import time
import threading
from pathlib import Path, PurePosixPath
from .interface import _training_trace, _limits, artifact_identity, canonical_hash, digest
from .model import RuntimeLM

REFUSAL_SCORE_BASIS = "provider_refusal_final_world_state"


def public_result(result, admission):
    """Only S may expose public execution traces; private scorer fields never escape."""
    score = result.get("official_score")
    status = result.get("outcome_class", "infrastructure_failure")
    valid_failure = status == "invalid_candidate"
    basis = REFUSAL_SCORE_BASIS if status == "provider_refusal" else "official_task_success"
    out = {
        "schema_version": 1, "benchmark": "APPW", **admission,
        "status": status, "official_success": score.get("success") if score else None,
        "score": float(score["success"]) if score else (0.0 if valid_failure else None),
        "score_basis": basis if score else (
            "invalid_deployment_program" if valid_failure else "missing_infrastructure_or_provider"),
        "usage": result.get("usage", {}), "model": result.get("model"),
        "n_llm_calls": result.get("n_llm_calls", 0),
        "n_env_executions": result.get("n_env_executions", 0),
        "wall_s": result.get("wall_s"), "termination": result.get("termination") or result.get("episode_over_reason"),
        "infrastructure_error": result.get("infrastructure_error"),
        "provider_refusal": result.get("provider_refusal"),
        "episode_dir": result.get("episode_dir"),
    }
    if admission["phase"] == "S":
        out["trajectory"] = result.get("trajectory", "")
        out["task_instruction"] = result.get("public_instruction")
    return out

def _score_refused_episode(result, runtime, admission, output, scorer):
    """Score the final world state after a refusal.

    The official scorer evaluates the final world state actually left and the status stays
    provider_refusal. Without a cleanly closed world there is no state to score: that is the
    decision-format path's infrastructure outcome, never a fabricated score.
    """
    world = result.get("world") or {}
    if world.get("closed_cleanly") and result.get("infrastructure_error") is None:
        result["official_score"] = runtime.score_outputs(
            admission["task_id"], world["experiment_name"], world["outputs_dir"],
            output / "provider_refusal_score", scorer_data=scorer)
        result["termination"] = "provider_refusal"
        return
    error = {"stage": "world_close_after_provider_refusal", "type": "WorldNotClosedCleanly",
             "message": "the world did not close cleanly after the provider refusal; no final state to score"}
    if result.get("infrastructure_error") is not None:
        error["cause"] = result["infrastructure_error"]
    result.update(outcome_class="infrastructure_failure", infrastructure_error=error)


PACKAGE_MEMBER_BYTES = 600_000  # trusted serializer per-file MAX_BYTES


def _syntax_invalid_package(spec, error, lm):
    """Descriptor for a package that the trusted serializer's syntax-only parse rejected.

    Returns None, so the caller re-raises the original error unchanged, unless all
    of these hold: phase S/V, a package artifact, an executor without a latched
    refusal, and a SyntaxError that names a real .py member whose exact bytes
    reproduce the same error. Phase T and every other exception, including all
    other packaging rejections, keep their previous behavior.
    """
    artifact = spec.get("artifact")
    if (spec.get("phase") not in {"S", "V"} or not isinstance(artifact, dict)
            or artifact.get("kind") != "package" or getattr(lm, "refusal", None)):
        return None
    rel = error.filename
    if not isinstance(rel, str) or not rel.endswith(".py"):
        return None
    if PurePosixPath(rel).is_absolute() or ".." in PurePosixPath(rel).parts:
        return None
    root = Path(artifact["path"])
    member = root / rel
    if (root.is_symlink() or not root.is_dir() or member.resolve() != root.resolve() / rel
            or not member.is_file()):
        return None
    with open(member, "rb") as handle:
        data = handle.read(PACKAGE_MEMBER_BYTES + 1)
    if len(data) > PACKAGE_MEMBER_BYTES:
        return None
    try:
        ast.parse(data.decode("utf-8"), filename=rel)  # syntax only, exactly as the serializer
    except SyntaxError as again:
        if (type(again), again.msg, again.lineno, again.offset) != (
                type(error), error.msg, error.lineno, error.offset):
            return None
    except ValueError:  # bytes changed after the trusted read; keep the original error
        return None
    else:
        return None
    return {"kind": "package", "entry": artifact.get("entry", "harness"),
            "invalid_candidate": {"stage": "trusted_package_snapshot", "type": type(error).__name__,
                                  "message": error.msg, "file": rel, "file_sha256": digest(data),
                                  "lineno": error.lineno, "offset": error.offset}}


def _invalid_candidate_result(spec, admission, artifact, limits, output, lm):
    """A package that cannot load scores zero before any world or model call starts."""
    usage = {key: 0 for key in ("input_tokens", "output_tokens",
                                "cache_read_input_tokens", "cache_write_input_tokens")}
    out = public_result({"outcome_class": "invalid_candidate", "official_score": None,
                         "infrastructure_error": None, "provider_refusal": None, "usage": usage,
                         "episode_dir": str(output / "episode"), "trajectory": ""}, admission)
    out.update(run_id=spec["run_id"], artifact_kind=artifact["kind"], decision_format_failures=0,
               resource_limits=limits, callback_injected=lm is not None,
               invalid_candidate=artifact["invalid_candidate"], raw_episode_result=None)
    return out


_PROCESS_LOCK = threading.Lock()


def run_episode(spec, *, open_episode, admit, package_loader, lm=None):
    """Admit the serialized artifact before opening a worker. The session provides the
    runtime, its model exception types, a gateway delegate, the data roots, worker routing and preflight.
    An injected DSPy delegate renders its own demonstrations.
    """
    with _PROCESS_LOCK:
        invalid = None
        try:
            artifact, harness_hash = artifact_identity(spec.get("artifact"), package_loader=package_loader)
        except SyntaxError as error:
            invalid = _syntax_invalid_package(spec, error, lm)
            if invalid is None:
                raise
            artifact, harness_hash = invalid, canonical_hash(invalid)
        admission = admit(spec, harness_hash)
        limits = _limits(spec)
        if artifact["kind"] == "dspy_program" and lm is None:
            raise ValueError("dspy_program requires its native trusted decision callback")
        if invalid is not None:
            return _invalid_candidate_result(spec, admission, artifact, limits, Path(spec["output_dir"]), lm)
        with open_episode(spec, artifact, admission) as session:
            return _execute(spec, session, artifact, admission, limits, lm)


def _execute(spec, session, artifact, admission, limits, lm):
    runtime = session.runtime
    delegate = lm if lm is not None else session.delegate
    model = RuntimeLM(delegate, session.runtime_model,
                      default_stops=None if artifact["kind"] in {"code", "package", "dspy_program"} else ["```\n"])
    worker, scorer, output = session.worker_data, session.scorer_data, Path(session.output)
    if model.settings.get("model_id") != spec["model"]["model_id"]:
        raise ValueError("Executor differs from the declared model")
    if model.settings.get("max_tokens", 0) > limits["max_tokens"]:
        raise ValueError("Executor exceeds the token limit")
    model.deadline = time.monotonic() + limits["episode_wall_seconds"]
    with session.routing(admission, limits, model):
        if not session.preflight(worker_data=worker, scorer_data=scorer,
                                 task_ids=[admission["task_id"]], check_scope=True)["systemd_user_scope"]:
            raise RuntimeError("AppWorld requires an isolated process resource scope")
        common = dict(task_id=admission["task_id"], split=admission["official_split"],
                      episode_dir=output / "episode", lm=model, worker_data=worker, scorer_data=scorer,
                      label=output.name, resource_scope=True)
        if artifact["kind"] in {"code", "package"}:
            result = runtime.run_candidate_episode(candidate_source=artifact["source"], **common)
        else:
            instructions = None
            if artifact["kind"] == "react_instruction":
                instructions = artifact["text"]
                if artifact.get("playbook"):
                    instructions += "\n\n" + str(artifact["playbook"])
                if artifact.get("demonstrations") and not spec.get("decision_callback"):
                    raise ValueError("demonstrations require their native decision callback")
            # Native DSPy callback renders its own instruction/demo set; the outer
            # environment prompt retains the frozen official reference scaffold.
            result = runtime.run_react_episode(key_instructions=instructions,
                                               max_llm_calls=limits["max_llm_calls"],
                                               max_env_calls=limits["max_env_calls"], **common)

    policy_stop = "decision_format_failure" if model.decision_format_failure else model.resource_limit
    if policy_stop and not model.budget_exhausted and not model.refusal:
        world = result.get("world") or {}
        if world.get("closed_cleanly"):
            # A resource- or format-stopped policy is scored on its actual
            # final world state, never assigned a synthetic failure score.
            result["official_score"] = runtime.score_outputs(
                admission["task_id"], world["experiment_name"], world["outputs_dir"],
                output / ("decision_format_score" if model.decision_format_failure
                          else "resource_limit_score"), scorer_data=scorer)
            result["infrastructure_error"] = None
            result["outcome_class"] = "task_success" if result["official_score"]["success"] else "task_failure"
            result["termination"] = policy_stop
    if model.refusal and not model.budget_exhausted and result.get("outcome_class") == "provider_refusal":
        _score_refused_episode(result, runtime, admission, output, scorer)
    if model.budget_exhausted:
        result["outcome_class"] = "budget_exhausted"
        result["official_score"] = None
    if admission["phase"] == "S":
        result["trajectory"] = _training_trace(result)
    out = public_result(result, admission)
    if out["score_basis"] == REFUSAL_SCORE_BASIS:
        out.update(refusal_role=model.refusal_role or "executor",
                   optimizer_failure_penalty=False)
        if model.refusal_detail is not None:
            out["refusal"] = model.refusal_detail
    out["usage"] = model.actual_usage()

    return out
