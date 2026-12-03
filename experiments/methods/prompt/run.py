#!/usr/bin/env python3
"""Run one pinned native prompt optimizer; root supplies benchmark/model hooks."""
from __future__ import annotations
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from .profiles import native_profile
from .runtime import PromptContext, search_time_budget, is_budget_stop, native_cause


def error_record(exc):
    """Record the original failure, not a NativeHandlerEscape wrapper around it."""
    cause = native_cause(exc)
    record = {"type": type(cause).__name__, "message": str(cause)}
    if cause is not exc:
        record["escaped_native_handlers"] = True
    return record


def finish_failure(ctx, exc, stage):
    """Preserve completed work without turning interruption into valid selection."""
    ctx.finish(ctx.seed_artifact, "failed_with_seed_fallback",
               error={**error_record(exc), "stage": stage})


def run_prompt_method(request, hooks):
    from .controllers import CONTROLLERS
    ctx = PromptContext(request, hooks)
    budget = search_time_budget()
    if budget is not None:  # the reserve projection follows this run's nomination path
        budget.set_nomination_provider(ctx.nomination_episodes)
    profile = native_profile(ctx.method, request["setting"], ctx.seed, len(ctx.search),
                             len(ctx.selection), request.get("native_overrides"))
    if request.get("native_profile") is not None and request["native_profile"] != profile:
        raise ValueError("Native profile changed since the run configuration was frozen")
    artifact, details, native_selection = None, None, False
    try:
        artifact, details, native_selection = CONTROLLERS[ctx.method](ctx, profile)
    except BaseException as exc:
        ctx.enter_nomination_phase("run_prompt_method")
        if is_budget_stop(exc):
            ctx.note_budget_stop(exc, where="native_search")
            cause = error_record(exc)
            extra = {"escaped_native_handlers": True} if cause.get("escaped_native_handlers") else {}
            ctx.event("search_budget_exhausted", error_type=cause["type"], error=cause["message"],
                      budget_stop_reason=ctx.budget_stop_reason, **extra)
        else:
            finish_failure(ctx, exc, "native_search")
            raise
    else:
        ctx.enter_nomination_phase("run_prompt_method")
    if artifact is None or not native_selection:
        try:
            artifact = ctx.validation_nominate(artifact)
        except BaseException as exc:
            if not is_budget_stop(exc):
                finish_failure(ctx, exc, "nomination")
                raise
            ctx.note_budget_stop(exc, where="nomination")
            artifact = ctx.seed_artifact
    # Returning the seed after valid native selection is a normal outcome.
    # A startup-only budget stop is reported separately from completed search.
    if ctx.budget_interrupted and not ctx.complete_validation and not native_selection:
        status = "budget_exhausted_before_valid_nomination_seed_fallback"
    else:
        status = "completed_with_budget_stop" if ctx.budget_interrupted else "completed"
    return ctx.finish(artifact, status, details)
