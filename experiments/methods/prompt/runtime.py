"""Trusted host glue shared by five native prompt optimizers, not a search algorithm.

All benchmark execution/model costs are injected from root-owned hooks. No T task
is accepted by this module. Run each optimizer in its own process: native packages
have global registries which are intentionally not shared between optimizers.
"""
from __future__ import annotations
import functools
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import threading


# The gateway reports a refusal after retrying the same request or finding a cached refusal.
REFUSAL_STOP_REASONS = frozenset({"refusal", "content_filtered", "guardrail_intervened"})


class SearchBudgetStop(RuntimeError):
    # an instance carries "time" when the search deadline stopped the search.
    reason = "budget"


class ProviderRefusal(BaseException):
    """Escape native format-retry handlers without reissuing a refused request.

    Retained for callers that import this exception and for interpreting recorded refusals.
    """
    pass


class OptimizerCallRefused(RuntimeError):
    """an optimizer-side call the provider still declined after the gateway's retries.

    An ordinary exception: each method's native path for a failed proposal handles it, so
    that step yields no candidate and the search continues. The stop reason is an
    attribute, never message text (run-stop and provenance layers match by substring).
    """
    def __init__(self, message, *, role=None, model_id=None, episode_id=None, request_sha256=None,
                 stop_reason=None, event_id=None, attempts=None, memo_hit=False):
        super().__init__(message)
        self.role, self.model_id, self.episode_id = role, model_id, episode_id
        self.request_sha256, self.stop_reason, self.event_id = request_sha256, stop_reason, event_id
        self.attempts, self.memo_hit = attempts, memo_hit

    @classmethod
    def from_record(cls, record, message=None):
        fields = refused_call_fields(record)
        if message is None:
            message = (f"Optimizer call declined by the model provider after {fields['attempts']} attempt(s) "
                       f"(role {fields['role']}); this step yields no candidate")
        return cls(message, **fields)


def refused_call(record):
    """True for a model call the gateway returned refused (retries exhausted, or memo hit)."""
    return bool(record.get("refusal")) or record.get("stop_reason") in REFUSAL_STOP_REASONS


def refused_call_fields(record):
    """The exception attributes of a refused call, from its gateway record."""
    return {"role": record.get("role"), "model_id": record.get("model_id"), "episode_id": record.get("episode_id"),
            "request_sha256": record.get("request_sha256"), "stop_reason": record.get("stop_reason"),
            "event_id": record.get("event_id"), "attempts": record.get("refusal_attempt"),
            "memo_hit": bool(record.get("refusal_memo_hit"))}


def search_time_budget():
    from ...common import time_budget
    return time_budget


class NativeHandlerEscape(BaseException):
    """Carry a genuine budget/infrastructure/adapter failure through native handlers.

    Pinned DSPy 3.4.1 catches ``Exception`` in BootstrapFewShot, Evaluate's
    ParallelExecutor, ``eval_candidate_program`` (any failure becomes candidate
    score 0.0) and the grounded proposer (which silently drops program/data
    awareness); Optuna catches ``Exception`` per trial. Like ProviderRefusal, a
    BaseException crosses all of them, so such a failure is never skipped,
    zero-scored or absorbed. The original exception is ``__cause__``: it is the
    recorded type, and ``is_budget_stop`` already walks the cause chain.
    """


def escape_native_handlers(function):
    """Re-raise any ``Exception`` from ``function`` as NativeHandlerEscape (cause kept).

    BaseExceptions (ProviderRefusal, an existing escape, interrupts) pass unchanged.
    """
    @functools.wraps(function)
    def escaping(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except Exception as error:
            raise NativeHandlerEscape(f"{type(error).__name__}: {error}") from error
    return escaping


def native_cause(exc):
    """The original failure behind any NativeHandlerEscape wrappers."""
    while isinstance(exc, NativeHandlerEscape) and exc.__cause__ is not None:
        exc = exc.__cause__
    return exc


def is_budget_stop(exc):
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, SearchBudgetStop) or type(exc).__name__ == "BudgetExhausted":
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n")
    temporary.replace(path)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def instruction_artifact(text):
    return {"kind": "react_instruction", "text": str(text), "demonstrations": []}


class PromptContext:
    def __init__(self, request, hooks):
        self.request, self.hooks = request, hooks
        self.method, self.benchmark = request["method"], request["benchmark"]
        self.seed = int(request["optimizer_seed"])
        self.run_id = request["run_id"]
        self.run_dir = Path(request["run_dir"]).resolve()
        # Benchmark hook constructors may pre-create their isolated runtime
        # subdirectory, but an optimizer result can never be silently resumed.
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if (self.run_dir / "REQUEST.json").exists():
            raise FileExistsError("Optimizer run already has a frozen request")
        self.search = list(request["search_task_ids"])
        self.selection = list(request["selection_task_ids"])
        self.task_aliases = {"task_" + hashlib.sha256(t.encode()).hexdigest()[:20]: t
                             for t in self.search + self.selection}
        self.alias_for_task = {task: alias for alias, task in self.task_aliases.items()}
        if not self.search or not self.selection or set(self.search) & set(self.selection):
            raise ValueError("S/V must be nonempty and disjoint")
        if request.get("test_task_ids"):
            raise ValueError("Do not supply final test tasks to an optimizer")
        self.seed_artifact = dict(request.get("seed_artifact") or instruction_artifact(
            "Complete the task using the available tools; inspect observations and verify the result."))
        self._lock = threading.RLock()
        self.artifacts, self.evaluations, self.complete_validation = {}, [], {}
        self._latest_validation = {}
        self._calls = 0
        self._nomination = False
        self.budget_interrupted = False
        self.budget_stop_reason = None
        self.native_result = None
        self.native_v_selection = False
        self.nomination_candidates = []
        self.register(self.seed_artifact)
        write_json(self.run_dir / "REQUEST.json", request)

    def event(self, kind, **fields):
        with self._lock:
            with (self.run_dir / "events.jsonl").open("a") as stream:
                stream.write(canonical({"event": kind, **fields}) + "\n")

    def register(self, artifact):
        key = digest(artifact)
        with self._lock:
            if key not in self.artifacts:
                self.artifacts[key] = artifact
                write_json(self.run_dir / "artifacts" / (key + ".json"), artifact)
        return key

    def check_budget(self):
        remaining = self.hooks.remaining_budget()
        reserve = 0 if self._nomination else float(self.request.get("nomination_reserve_usd", 0))
        if remaining is not None and float(remaining) <= reserve:
            raise SearchBudgetStop("Search allocation exhausted; nomination reserve is protected")
        budget = None if self._nomination else search_time_budget()
        if budget is not None and budget.search_time_exhausted(where="check_budget") is not None:
            # the search deadline gives the same stop signal as the money budget.
            stop = SearchBudgetStop("Search time budget exhausted at the search deadline; nomination time is reserved")
            stop.reason = "time"
            raise stop

    def text(self, prompt, role):
        self.check_budget()
        lm = self.hooks.optimizer_lm(role)
        text, record = lm.call([{"role": "user", "content": prompt}], tag=role)
        self.event("optimizer_call", role=role, record=record)
        if refused_call(record):
            record = dict(record, role=record.get("role") or role)
            self.note_optimizer_call_refused(record)
            raise OptimizerCallRefused.from_record(record)
        if not text.strip():
            self.event("empty_optimizer_generation", role=role, stop_reason=record.get("stop_reason"))
        return text

    def note_optimizer_call_refused(self, record):
        """event for an optimizer call returned refused; the caller's step yields no candidate."""
        fields = refused_call_fields(record)
        self.event("optimizer_call_refused", **{key: fields[key] for key in (
            "role", "model_id", "request_sha256", "stop_reason", "attempts", "memo_hit", "event_id")})

    def task(self, task_id):
        if task_id not in set(self.search + self.selection):
            raise ValueError("Task outside this run's declared S/V")
        return self.hooks.public_task(task_id)

    def evaluate(self, artifact, task_id, phase=None, decision_handler=None):
        artifact_id, phase, ordinal, trial_seed = self._prepare_evaluation(artifact, task_id, phase)
        record = self.hooks.evaluate(artifact, task_id, phase, trial_seed,
                                     decision_handler=decision_handler)
        return self._record_evaluation(artifact_id, task_id, phase, ordinal, trial_seed, record, decision_handler)

    def _prepare_evaluation(self, artifact, task_id, phase):
        phase = phase or ("S" if task_id in self.search else "V")
        allowed = self.search if phase == "S" else self.selection if phase == "V" else []
        if task_id not in allowed:
            raise ValueError("Optimizer attempted task outside phase manifest")
        self.check_budget()
        artifact_id = self.register(artifact)
        with self._lock:
            self._calls += 1
            ordinal = self._calls
        # Distinct attempts are distinct stochastic trials; common final test
        # blocks are assigned by the independent evaluator, never this function.
        trial_seed = int(hashlib.sha256(f"{self.seed}|{phase}|{ordinal}|{task_id}".encode()).hexdigest()[:8], 16)
        return artifact_id, phase, ordinal, trial_seed

    def _record_evaluation(self, artifact_id, task_id, phase, ordinal, trial_seed, record, decision_handler=None):
        if decision_handler is not None:
            role = getattr(decision_handler, "campaign_role", "executor")
            record["decision_model_role"] = role
            record["evaluation_purpose"] = ("bootstrap_demonstration_generation" if "bootstrap_teacher" in role
                                            else "fixed_executor_candidate_scoring")
        status = record.get("status")
        # Use the benchmark score when present. A refusal without a score stays unscored.
        if status in {"infrastructure_failure", "missing"} or (status == "provider_refusal" and record.get("score") is None):
            raise RuntimeError("Non-score episode: " + str(status))
        score = float(record["score"])
        if not math.isfinite(score):
            raise ValueError("Official reward must be finite")
        if not 0 <= score <= 1:
            raise ValueError("Hook must provide declared normalized score in [0,1] and retain native_score separately")
        if phase == "V":
            record = {k: v for k, v in record.items() if k not in {"trajectory", "feedback", "messages", "answer"}}
        row = {"artifact_id": artifact_id, "task_id": task_id, "phase": phase,
               "trial_seed": trial_seed, "ordinal": ordinal, **record}
        with self._lock:
            self.evaluations.append(row)
            self.event("evaluation", **row)
            if phase == "V":
                values = self._latest_validation.setdefault(artifact_id, {})
                values[task_id] = score
                if set(values) >= set(self.selection):
                    self.complete_validation[artifact_id] = self.aggregate(values, "V")
                    write_json(self.run_dir / "VALIDATED_INCUMBENTS.json", self.complete_validation)
        return row

    def evaluate_many(self, artifact, task_ids, phases=None, decision_handler=None):
        tasks = list(task_ids)
        phases = list(phases) if phases is not None else [None] * len(tasks)
        if len(phases) != len(tasks):
            raise ValueError("Panel phase/task lengths differ")
        workers = int(self.request.get("evaluation_workers", 1))
        # Native DSPy teacher tracing is context-bound; never pickle a live
        # Predictor or silently replace it with plain instruction rendering.
        if workers <= 1 or len(tasks) <= 1 or decision_handler is not None or artifact.get("kind") == "dspy_program":
            return [self.evaluate(artifact, task, phase, decision_handler) for task, phase in zip(tasks, phases)]
        from .parallel import ordered_panel_records
        prepared = [self._prepare_evaluation(artifact, task, phase) for task, phase in zip(tasks, phases)]
        jobs = [{"task_id": task, "phase": item[1], "trial_seed": item[3], "ordinal": item[2]} for task, item in zip(tasks, prepared)]
        rows = []
        by_ordinal = {item[2]: (task, item) for task, item in zip(tasks, prepared)}
        first_error = None
        while jobs and first_error is None:
            records = ordered_panel_records(self.request, artifact, jobs,
                budget_phase="selection" if self._nomination else "search", workers=workers,
                hooks_factory=self.request["hooks_factory"])
            returned, scored_refusal = set(), False
            try:
                for record in records:
                    job = record.pop("_panel_job")
                    returned.add(job["ordinal"])
                    task, item = by_ordinal[job["ordinal"]]
                    artifact_id, phase, ordinal, trial_seed = item
                    try:
                        rows.append(self._record_evaluation(artifact_id, task, phase, ordinal, trial_seed, record))
                    except BaseException as exc:
                        # Already-running episodes settle and valid results remain
                        # registered even when a sibling has a non-score outcome.
                        first_error = first_error or exc
                    else:
                        scored_refusal = scored_refusal or rows[-1].get("status") == "provider_refusal"
            except BaseException as exc:
                first_error = first_error or exc
            # After a scored refusal, submit the remaining panel jobs with their original seeds.
            rest = [job for job in jobs if job["ordinal"] not in returned]
            jobs = rest if scored_refusal and len(rest) < len(jobs) else []
        if first_error is not None:
            raise first_error
        if len(rows) != len(tasks):
            raise RuntimeError("Parallel panel returned incomplete records without an error")
        return rows

    def aggregate(self, scores, phase):
        weights = self.weights(phase)
        total = sum(float(weights.get(t, 1)) for t in scores)
        return sum(float(weights.get(t, 1)) * s for t, s in scores.items()) / total

    def weights(self, phase):
        weights = self.request.get("task_weights", {}).get(phase, {})
        if weights or self.benchmark not in {"SCIW", "SCIENCEWORLD"}:
            return weights
        ids = self.search if phase == "S" else self.selection
        counts = {}
        for t in ids:
            kind = t.rsplit(":", 1)[0]
            counts[kind] = counts.get(kind, 0) + 1
        return {t: 1.0 / counts[t.rsplit(":", 1)[0]] for t in ids}

    def metric_contribution(self, task_id, score, phase):
        ids = self.search if phase == "S" else self.selection
        weights = self.weights(phase)
        return float(score) * len(ids) * float(weights.get(task_id, 1)) / sum(float(weights.get(t, 1)) for t in ids)

    def nomination_episodes(self):
        """reserve input: the V episodes the nomination path would still run now."""
        if self.native_v_selection and self.complete_validation:
            return 0  # validation_nominate then returns the best validated candidate unevaluated
        return int(self.request.get("nomination_max_candidates", 3)) * len(self.selection)

    def enter_nomination_phase(self, where):
        """the search is over; its deadline freezes, so nomination is never time-stopped."""
        budget = search_time_budget()
        if budget is not None:
            budget.enter_nomination_phase(where=where)

    def note_budget_stop(self, exc=None, *, where):
        """Record a budget stop: money ("budget") or the search deadline ("time").

        The first stop's reason is kept; a time stop writes search_time_exhausted once.
        """
        with self._lock:
            self.budget_interrupted = True
            if self.budget_stop_reason is not None:
                return
            budget = search_time_budget()
            self.budget_stop_reason = "budget" if budget is None else budget.stop_reason(exc)
            if self.budget_stop_reason == "time":
                record = dict(budget.stop_record() or {})
                if "where" in record:
                    record["observed_where"] = record.pop("where")
                self.event("search_time_exhausted", **record, where=where)

    def validation_nominate(self, preferred=None):
        """A declared bounded final V-selection extension, not a replacement loop."""
        self.enter_nomination_phase("validation_nominate")
        self._nomination = True
        if hasattr(self.hooks, "set_phase"):
            self.hooks.set_phase("selection")
        if preferred is not None:
            self.register(preferred)
        candidates = []
        if preferred is not None:
            candidates.append(digest(preferred))
        if self.native_v_selection and self.complete_validation:
            key = max(self.complete_validation, key=self.complete_validation.get)
            return self.artifacts[key]
        by_candidate = {}
        coverage = {}
        for row in self.evaluations:
            if row["phase"] == "S":
                by_candidate.setdefault(row["artifact_id"], []).append(float(row["score"]))
                coverage.setdefault(row["artifact_id"], set()).add(row["task_id"])
        if self.method == "OPRO":
            required = set(self.request.get("working_search_task_ids") or self.search)
            by_candidate = {key: values for key, values in by_candidate.items() if coverage[key] >= required}
        ranked = sorted(by_candidate, key=lambda k: (-sum(by_candidate[k]) / len(by_candidate[k]), k))
        if self.method == "PROTEGI":
            candidates += [self.register(artifact) for artifact in self.nomination_candidates]
        else:
            candidates += ranked[:int(self.request.get("nomination_shortlist", 2))]
        candidates.append(digest(self.seed_artifact))
        candidates = list(dict.fromkeys(candidates))[:int(self.request.get("nomination_max_candidates", 3))]
        for key in candidates:
            if key in self.complete_validation:
                continue
            try:
                artifact = self.artifacts[key]
                handler = self.hooks.frozen_decision_handler(artifact) if artifact.get("kind") == "dspy_program" else None
                self.evaluate_many(artifact, self.selection, ["V"] * len(self.selection), handler)
            except BaseException as exc:
                if is_budget_stop(exc):
                    self.note_budget_stop(exc, where="validation_nominate")
                    break
                raise
        if self.complete_validation:
            # Stable deterministic tie: preserve supplied native nomination if it
            # is tied with the maximum; otherwise canonical candidate hash.
            maximum = max(self.complete_validation.values())
            preferred_id = digest(preferred) if preferred is not None else None
            if preferred_id in self.complete_validation and self.complete_validation[preferred_id] == maximum:
                return preferred
            key = sorted(k for k, v in self.complete_validation.items() if v == maximum)[0]
            return self.artifacts[key]
        return self.seed_artifact


    def finish(self, artifact, status, native_details=None, error=None):
        key = self.register(artifact)
        result = {"method": self.method, "benchmark": self.benchmark, "run_id": self.run_id,
                  "status": status, "artifact_id": key, "artifact": artifact,
                  "returned_seed": key == digest(self.seed_artifact),
                  "budget_interrupted": self.budget_interrupted,
                  "num_evaluations": len(self.evaluations), "num_candidates": len(self.artifacts),
                  "native_details": native_details, "error": error,
                  "test_feedback_used": False}
        if self.budget_interrupted:
            # money stops record "budget"; RESULT bytes are unchanged without a stop.
            result["budget_stop_reason"] = self.budget_stop_reason or "budget"
        write_json(self.run_dir / "RETURNED_ARTIFACT.json", artifact)
        write_json(self.run_dir / "RESULT.json", result)
        return result
