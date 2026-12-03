"""Trusted transport/boundary adapter shared by native code-method runners.

This module does not choose candidates or replace an optimizer. Hooks execute in
the trusted orchestration process. Candidate source is always passed as data to
the benchmark adapter and is never imported by this module.
"""
from __future__ import annotations

import fcntl
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import shutil
import threading
import time
import uuid
from typing import Any

from ...common.stacks import run_stack

PROFILE_FILES = {"claude": "profiles.json", "gpt": "profiles_gpt.json", "qwen": "profiles_qwen.json"}

# Provider stop reasons of a declined model call.
DECLINED_STOP_REASONS = ("refusal", "content_filtered", "guardrail_intervened")
_STOP_LOCK = threading.Lock()


class BudgetStop(BaseException):
    """Escape native broad ``except Exception`` retry loops at a hard budget cap.

    ``reason`` is "budget" for the shared money cap and "time" for the search deadline.
    """

    reason = "budget"


class ProviderStop(BaseException):
    """run stop on a provider refusal, kept only as a fail-closed alarm path.

    PROVIDER_STOP.json and refusal-named hook errors still raise it; a run never writes the marker.
    """


class EvaluationStop(BaseException):
    """An unscored evaluator cannot be treated as a bad candidate or repaired."""


class MethodFailure(RuntimeError):
    pass


class ProviderCallRefused(RuntimeError):
    """One model call that the provider still declined after the gateway's retries.

    An ordinary error: native code handles it as a failed call, so that step yields no
    candidate and the method continues. The message never names the stop reason, because
    several layers classify errors by substring; it is kept in ``stop_reason``.
    """

    def __init__(self, message, *, role=None, model_id=None, episode_id=None, request_sha256=None,
                 stop_reason=None, event_id=None, attempts=None, memo_hit=False):
        super().__init__(message)
        self.role, self.model_id, self.episode_id = role, model_id, episode_id
        self.request_sha256, self.stop_reason, self.event_id = request_sha256, stop_reason, event_id
        self.attempts, self.memo_hit = attempts, memo_hit

    @classmethod
    def from_record(cls, record, message=None):
        attempts, role = record.get("refusal_attempt"), record.get("role")
        if message is None:
            message = (f"Model call declined by the model provider after {attempts} attempt(s) (role {role}); "
                       "this step yields no candidate")
        return cls(message, role=role, model_id=record.get("model_id"), episode_id=record.get("episode_id"),
                   request_sha256=record.get("request_sha256"), stop_reason=record.get("stop_reason"),
                   event_id=record.get("event_id"), attempts=attempts,
                   memo_hit=bool(record.get("refusal_memo_hit")))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str) + "\n")
    os.replace(temporary, path)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_hook(name: str):
    module, attr = name.split(":", 1)
    return getattr(importlib.import_module(module), attr)


def _time_budget():
    from ...common import time_budget
    return time_budget


def _budget_stop_reason(exc=None):
    """"time" or "budget" for a budget stop. Never raises: the stop itself must not fail on its label."""
    module = _time_budget()
    if module is not None:
        try:
            return "time" if module.stop_reason(exc) == "time" else "budget"
        except Exception:  # noqa: BLE001 - fall back to the exception chain below
            pass
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if getattr(exc, "reason", None) == "time":
            return "time"
        exc = exc.__cause__ or exc.__context__
    return "budget"


def _time_stop_record():
    module = _time_budget()
    if module is None:
        return None
    try:
        record = module.stop_record()
    except Exception:  # noqa: BLE001 - the event still records where the stop was seen
        return None
    return dict(record) if isinstance(record, dict) else None


def _budget_stop(message, reason):
    stop = BudgetStop(message)
    stop.reason = reason
    return stop


class Context:
    def __init__(self, config_path: str | Path):
        self.config_path = Path(config_path).resolve()
        self.cfg = json.loads(self.config_path.read_text())
        self.method = self.cfg["method"].upper()
        profile_file = PROFILE_FILES[run_stack(self.cfg)]
        profiles = json.loads((Path(__file__).parent / profile_file).read_text())
        self.profile = {**profiles[self.method], **self.cfg.get("profile", {})}
        self.output = Path(self.cfg["output_dir"]).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.seed = Path(self.cfg["seed_artifact"]).resolve()
        if not self.seed.exists():
            raise FileNotFoundError(self.seed)
        self.run_id = self.cfg["run_id"]
        self.random_seed = int(self.cfg["seed"])
        self.search = list(self.cfg["search_tasks"])
        self.selection = list(self.cfg["selection_tasks"])
        self.panel = list(self.cfg.get("search_panel", self.search))
        if not self.panel or not set(self.panel) <= set(self.search):
            raise ValueError("Nonempty search_panel must be a subset of search_tasks")
        if set(self.search) & set(self.selection):
            raise ValueError("S/V task overlap")
        pool = self.cfg.get("optimizer_pool", profiles["models"]["portfolio"])
        self.models = [entry["model_id"] if isinstance(entry, dict) else entry for entry in pool]
        self.default_model = self.cfg.get("optimizer_default", profiles["models"]["default"])
        if self.default_model not in self.models:
            raise ValueError("Optimizer default must belong to common pool")
        self.hooks = {name: load_hook(ref) for name, ref in self.cfg["hooks"].items()}
        for name in ("model", "evaluate", "budget"):
            if name not in self.hooks:
                raise ValueError(f"Missing mandatory trusted hook: {name}")
        self.evaluation_count = 0
        self.events_path = self.output / "method_events.jsonl"
        self.completed_candidates: dict[str, dict] = {}
        self.native_result = None
        self.budget_stop_reason = None  # first budget stop this process saw: "budget" or "time"
        self._time_stop_logged = False

    def event(self, event, **fields):
        record = {"time": time.time(), "run_id": self.run_id, "method": self.method,
                  "event": event, **fields}
        with self.events_path.open("a") as stream:
            stream.write(json.dumps(record, default=str) + "\n")
        return record

    def _event_once(self, event, **fields):
        """Append ``event`` unless any process of this run already logged it.

        Native evaluator processes share the log, so the check and the append run under an
        exclusive lock on the log file.
        """
        record = {"time": time.time(), "run_id": self.run_id, "method": self.method,
                  "event": event, **fields}
        needle = '"event": ' + json.dumps(event)
        with self.events_path.open("a") as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            with self.events_path.open() as existing:
                for line in existing:
                    if needle in line:
                        try:
                            if json.loads(line).get("event") == event:
                                return None
                        except ValueError:
                            continue
            stream.write(json.dumps(record, default=str) + "\n")
        return record

    def _note_budget_stop(self, reason, *, where):
        """Keep the first stop reason and record a search deadline once per run."""
        with _STOP_LOCK:
            if self.budget_stop_reason is None:
                self.budget_stop_reason = reason
            if reason != "time" or self._time_stop_logged:
                return
            self._time_stop_logged = True
        self._event_once("search_time_exhausted", **{**(_time_stop_record() or {}), "where": where})

    def invoke(self, hook: str, request: dict):
        request = {"config_path": str(self.config_path), "run_id": self.run_id,
                   "method": self.method, "benchmark": self.cfg["benchmark"], **request}
        try:
            response = self.hooks[hook](request)
        except BaseException as exc:
            if isinstance(exc, BudgetStop) or type(exc).__name__ == "BudgetExhausted":
                reason = _budget_stop_reason(exc)
                self.event("budget_exhausted", hook=hook, detail=str(exc))
                write_json(self.output / "BUDGET_STOP.json", {"hook": hook, "detail": str(exc),
                                                               "budget_stop_reason": reason})
                self._note_budget_stop(reason, where="invoke:" + hook)
                raise _budget_stop(str(exc), reason) from exc
            if "refusal" in type(exc).__name__.lower():
                self.event("provider_refusal", hook=hook, detail=str(exc))
                write_json(self.output / "PROVIDER_STOP.json", {"hook": hook, "detail": str(exc)})
                raise ProviderStop(str(exc)) from exc
            if (hook == "evaluate" and isinstance(exc, Exception)) or type(exc).__name__ == "ReservationWaitTimeout":
                write_json(self.output / "EVALUATION_STOP.json", {
                    "hook": hook, "detail": str(exc), "type": type(exc).__name__,
                    "infrastructure_details": getattr(exc, "details", None)})
                raise EvaluationStop(str(exc)) from exc
            raise
        if isinstance(response, dict) and response.get("status") == "budget_exhausted":
            reason = response.get("budget_stop_reason")
            reason = reason if reason in ("budget", "time") else _budget_stop_reason()
            write_json(self.output / "BUDGET_STOP.json", {"hook": hook, "detail": response,
                                                           "budget_stop_reason": reason})
            self._note_budget_stop(reason, where="invoke:" + hook)
            raise _budget_stop(response.get("detail", "Budget hook stopped request"), reason)
        if isinstance(response, dict) and response.get("status") in ("provider_refusal", "refusal"):
            write_json(self.output / "PROVIDER_STOP.json", {"hook": hook, "detail": response})
            raise ProviderStop("Provider refusal; no rephrasing or rerouting")
        return response

    def gate(self, phase="search"):
        if (self.output / "PROVIDER_STOP.json").exists():
            raise ProviderStop("Run stopped after provider refusal")
        if (self.output / "EVALUATION_STOP.json").exists():
            raise EvaluationStop("Run stopped after an unscored evaluation")
        decision = self.invoke("budget", {"phase": phase})
        if not decision.get("allowed", False):
            reason = "time" if decision.get("budget_stop_reason") == "time" else "budget"
            if phase == "search":
                write_json(self.output / "BUDGET_STOP.json", decision)
                self._note_budget_stop(reason, where="gate")
            raise _budget_stop(decision.get("reason", "No spendable budget"), reason)
        return decision

    def model(self, messages, *, model=None, role="optimizer", max_tokens=None, tag="", **kwargs):
        self.gate()
        model = model or self.default_model
        if model not in self.models:
            raise ValueError("Optimizer attempted an undeclared model")
        result = self.invoke("model", {"messages": messages, "model_id": model, "role": role,
            "max_tokens": max_tokens or self.profile["max_tokens"], "tag": tag, **kwargs})
        if result.get("stop_reason") in DECLINED_STOP_REASONS:
            # the gateway already re-sent the identical request; only this call fails, never the run.
            record = result.get("record") if isinstance(result.get("record"), dict) else {}
            refused = ProviderCallRefused.from_record({
                **record, "role": record.get("role") or role, "model_id": record.get("model_id") or model,
                "stop_reason": record.get("stop_reason") or result.get("stop_reason"),
                "refusal_attempt": record.get("refusal_attempt") or 1})
            self.event("provider_call_refused", role=refused.role, model_id=refused.model_id,
                       request_sha256=refused.request_sha256, stop_reason=refused.stop_reason,
                       attempts=refused.attempts, memo_hit=refused.memo_hit, event_id=refused.event_id)
            raise refused
        if not isinstance(result.get("text"), str):
            raise MethodFailure("Model hook must return string text")
        return result

    def text(self, prompt, **kwargs):
        return self.model([{"role": "user", "content": prompt}], **kwargs)["text"]

    def evaluate(self, artifact, *, phase="search", tasks=None, trial=0, kind=None,
                 label="", stage=None):
        if phase not in ("search", "selection"):
            raise ValueError("Method process cannot run final test")
        eligible = self.search if phase == "search" else self.selection
        tasks = list(tasks if tasks is not None else (self.panel if phase == "search" else eligible))
        if not tasks or not set(tasks) <= set(eligible):
            raise ValueError("Evaluation request leaves the declared phase manifest")
        artifact = Path(artifact).resolve()
        if not artifact.exists():
            raise FileNotFoundError(artifact)
        self.gate(phase)
        self.evaluation_count += 1
        label = label or f"eval_{uuid.uuid4().hex}"
        result = self.invoke("evaluate", {"artifact_path": str(artifact),
            "artifact_kind": kind or self.profile["candidate_kind"], "phase": phase,
            "task_ids": tasks, "trial": trial, "feedback": phase == "search",
            "label": label, "stage": stage})
        if result.get("status") not in ("completed", "ok"):
            write_json(self.output / "EVALUATION_STOP.json", {"detail": result})
            raise EvaluationStop(f"Unscored evaluation cannot enter native search: {result.get('status')}")
        score = result.get("score")
        if not isinstance(score, (float, int)) or not math.isfinite(score):
            write_json(self.output / "EVALUATION_STOP.json", {"detail": result,
                "reason": "Evaluation lacks a finite official aggregate score"})
            raise EvaluationStop("Evaluation lacks a finite official aggregate score")
        if phase == "selection":
            result.pop("feedback", None)
            result.pop("trajectories", None)
        record = self.event("evaluation", artifact=str(artifact), phase=phase, task_ids=tasks,
                            trial=trial, score=score, label=label, stage=stage,
                            cost=result.get("cost"), per_task=result.get("per_task"))
        write_json(self.output / "evaluations" / f"{label}.json", {**record, "result": result})
        if phase == "search" and stage in (None, "full", 3):
            self.completed_candidates[str(artifact)] = {"score": float(score), "evaluation": label}
        return result

    def nominate(self, candidates, *, native=None):
        module = _time_budget()
        if module is not None:  # search is over: freeze the deadline (owner process only)
            module.enter_nomination_phase(where="ctx.nominate")
        # Explicit study extension only when the native method does not nominate
        # on V. Ties retain earliest candidate order, including the seed.
        paths = list(dict.fromkeys(str(Path(p).resolve()) for p in candidates))
        if native is not None:
            return Path(native), {"rule": "native", "selection_calls": 0}
        cap = int(self.profile.get("nomination_shortlist", 3))
        shortlist = paths[:cap]
        scored = []
        for path in shortlist:
            result = self.evaluate(path, phase="selection", label=f"nominate_{len(scored):02d}")
            scored.append({"path": path, "score": result["score"]})
        if not scored:
            raise MethodFailure("Empty nomination shortlist")
        best = max(scored, key=lambda row: row["score"])
        return Path(best["path"]), {"rule": "V shortlist, stable first-on-tie", "scores": scored}

    def _recorded_budget_stop_reason(self):
        """Reason in this run's BUDGET_STOP.json, which any process of the run may have written; else None."""
        path = self.output / "BUDGET_STOP.json"
        if not path.exists():
            return None
        try:
            value = json.loads(path.read_text())
        except (OSError, ValueError):
            return "budget"
        return "time" if isinstance(value, dict) and value.get("budget_stop_reason") == "time" else "budget"

    def freeze(self, artifact, *, status, metadata=None):
        artifact = Path(artifact)
        if (self.cfg["benchmark"] == "APPW" and artifact.is_file()
                and self.profile["candidate_kind"] in ("code", "workflow")):
            from .artifacts import materialize_code
            staged = self.output / ("frozen_support_" + uuid.uuid4().hex)
            materialize_code("APPW", artifact, staged, self.cfg.get("reference_package"))
            artifact = staged
        returned = self.output / ("returned_package" if artifact.is_dir() else "returned" + artifact.suffix)
        if artifact.is_dir():
            if any(p.is_symlink() for p in artifact.rglob("*")):
                raise MethodFailure("Candidate package contains symlink")
            shutil.copytree(artifact, returned, dirs_exist_ok=True)
            hashes = {str(p.relative_to(returned)): digest(p) for p in sorted(returned.rglob("*")) if p.is_file()}
        else:
            shutil.copyfile(artifact, returned)
            hashes = {returned.name: digest(returned)}
        result = {"status": status, "method": self.method, "run_id": self.run_id,
            "returned_artifact": str(returned), "artifact_kind": "package" if artifact.is_dir() else self.profile["candidate_kind"],
            "sha256": hashes, "evaluations": len(list((self.output / "evaluations").glob("*.json"))),
            "profile": self.profile, "metadata": metadata or {}, "final_test_executed": False}
        result["scripted_test_only"] = bool(self.cfg.get("scripted_test_only", False))
        result["development_only"] = bool(self.cfg.get("development_only") or self.cfg.get("development_canary")
                                           or self.cfg.get("scripted_test_only"))
        reason = self.budget_stop_reason or self._recorded_budget_stop_reason()
        if reason is not None:  # only a run that stopped at its money or time budget gains these
            result["budget_interrupted"] = True
            result["budget_stop_reason"] = reason
        write_json(self.output / "result.json", result)
        return result
