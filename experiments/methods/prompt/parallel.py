"""Ordered process-only execution of a preselected independent episode panel.

This module never chooses a task, candidate or trial seed. The parent native
controller supplies the complete panel, and the parent PromptContext registers
results in that same order. Each spawned process reconstructs trusted hooks,
sharing only the transactional cost ledger and immutable run configuration.
Native teacher/bootstrap decision closures must remain on the serial path.
"""
from __future__ import annotations

from concurrent.futures import CancelledError, ProcessPoolExecutor
import importlib
import json
import multiprocessing
import os
from pathlib import Path
import uuid


_V_PRIVATE = {"trajectory", "feedback", "messages", "answer"}


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix("." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(value, default=str, ensure_ascii=False) + "\n")
    temporary.replace(path)


def _episode(payload):
    request, artifact, job, factory_ref, frozen_dspy, diagnostic_path = payload
    try:
        module, name = factory_ref.split(":", 1)
        if factory_ref == "common.factory:make_prompt_hooks" and not frozen_dspy:
            request = dict(request, _prospective_evaluation_phase=job['phase'],
                           _prospective_evaluation_task_id=job['task_id'])
        hooks = getattr(importlib.import_module(module), name)(request)
        handler = hooks.frozen_decision_handler(artifact) if frozen_dspy else None
        record = hooks.evaluate(artifact, job["task_id"], job["phase"], job["trial_seed"],
                                decision_handler=handler)
        if job["phase"] == "V":
            record = {k: v for k, v in record.items() if k not in _V_PRIVATE}
        _write(diagnostic_path, {"job": job, "worker_pid": os.getpid(), "record": record})
        return record
    except BaseException as exc:
        _write(diagnostic_path, {"job": job, "worker_pid": os.getpid(),
                                "error_type": type(exc).__name__, "error": str(exc)})
        raise


def ordered_panel_records(request, artifact, jobs, *, budget_phase,
                          workers=4, hooks_factory,
                          frozen_dspy=False):
    """Yield records in native panel order, with at most ``workers`` in flight.

    ``jobs`` contains explicit task_id, phase (S/V), trial_seed and optionally
    parent ordinal. The caller owns all PromptContext bookkeeping and score
    validation. No parent hooks object, lock, model client or callback is pickled.
    ``budget_phase`` is the parent's current search/selection allocation, not
    automatically V=>selection: native adaptive V use must retain its reserve.
    Records carry ``_panel_job`` for original task/seed/ordinal association.
    Already-submitted successful records are yielded in order before the first
    worker exception is re-raised; no new work is submitted after that exception.
    All child results receive durable diagnostics. No model retry is added.
    """
    if budget_phase not in {"search", "selection"}:
        raise ValueError("Only optimizer search/selection allocation is permitted")
    jobs = list(jobs)
    if not jobs:
        return
    search, selection = set(request["search_task_ids"]), set(request["selection_task_ids"])
    for job in jobs:
        allowed = search if job["phase"] == "S" else selection if job["phase"] == "V" else set()
        if job["task_id"] not in allowed or not isinstance(job["trial_seed"], int):
            raise ValueError("Invalid or out-of-manifest panel job")
    if frozen_dspy and artifact.get("kind") != "dspy_program":
        raise ValueError("Only a frozen DSPy artifact can reconstruct a DSPy callback")
    config = dict(request, _initial_budget_phase=budget_phase)
    # Validate transport now instead of allowing spawn to fail after work starts.
    json.dumps((config, artifact, jobs))
    count = max(1, min(int(workers), len(jobs)))
    panel_dir = Path(request["run_dir"]) / "panel_transport" / uuid.uuid4().hex
    panel_dir.mkdir(parents=True, exist_ok=False)
    _write(panel_dir / "PANEL.json", {"budget_phase": budget_phase, "workers": count,
        "start_method": "spawn", "jobs": jobs, "hooks_factory": hooks_factory,
        "frozen_dspy": frozen_dspy, "run_id": request["run_id"]})
    payloads = [(config, artifact, job, hooks_factory, frozen_dspy,
                 str(panel_dir / f"{i:06d}.json")) for i, job in enumerate(jobs)]
    pool = ProcessPoolExecutor(max_workers=count, mp_context=multiprocessing.get_context("spawn"))
    pending = {}
    submitted = 0
    first_error = None
    stop_refill = False
    try:
        while submitted < count:
            pending[submitted] = pool.submit(_episode, payloads[submitted])
            submitted += 1
        index = 0
        while index < submitted:
            try:
                result = pending.pop(index).result()
            except CancelledError:
                pass
            except BaseException as exc:
                first_error = first_error or exc
                for future in pending.values():
                    future.cancel()
            else:
                # Maintain bounded work while preserving externally visible order.
                stop_refill = stop_refill or result.get("status") in {
                    "provider_refusal", "infrastructure_failure", "missing"}
                if first_error is None and not stop_refill and submitted < len(payloads):
                    pending[submitted] = pool.submit(_episode, payloads[submitted])
                    submitted += 1
                yield {**result, "_panel_job": jobs[index]}
            index += 1
        if first_error is not None:
            raise first_error
    finally:
        for future in pending.values():
            future.cancel()
        # Let already-running, charged episodes settle before the run exits.
        pool.shutdown(wait=True, cancel_futures=True)
