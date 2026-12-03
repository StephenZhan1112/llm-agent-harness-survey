"""ACE agentic offline no-GT accepted controller port, now budget-controlled.

Uses unmodified accepted ace_playbook validation and pinned playbook operations.
Model roles and task execution are dependency-injected; there is no extra
score-based admission gate. A completed curate step becomes the incumbent.
Before any curation the incumbent is the method-native initial playbook, the
exact bytes of the first evaluation, never the configured display sentinel.
"""
import json
import os
from pathlib import Path
import random
import string
import uuid

from .context import BudgetStop, MethodFailure, ProviderCallRefused, digest, write_json

NATIVE_SEED_NAME = "native_seed_playbook.txt"


def render_reflector(template, playbook, feedback, history, *, task="Search episode",
                     predicted="See full conversation history below"):
    # The accepted Tau core uses five positional fields; AppWorld-derived
    # benchmark templates instead use named double-brace substitutions.
    fields = [field for _, field, _, _ in string.Formatter().parse(template) if field is not None]
    if fields.count("") == 5:
        return template.format(task, history, predicted, feedback, playbook)
    replacements = {"ground_truth_code": "", "test_report": feedback,
        "generated_code": "See full conversation history below", "generated_rationale": "N/A",
        "spec_or_api_docs": "See full conversation history below", "execution_error": "See history",
        "playbook": playbook or "N/A", "previous_reflection": "N/A"}
    for key, value in replacements.items():
        template = template.replace("{{" + key + "}}", value)
    return template + "\n\nFull conversation history:\n" + history


def render_curator(template, reflection, playbook, task, history, *, current_step=1,
                   total_samples=1, token_budget=80000, playbook_stats=None):
    return template.format(initial_generated_code="See full conversation history below",
        final_generated_code="See full conversation history below", guidebook=reflection,
        current_playbook=playbook, question_context=task, gt=None,
        recent_reflection=reflection, current_step=current_step, total_samples=total_samples,
        token_budget=token_budget, playbook_stats=json.dumps(playbook_stats or {}, indent=2)) + \
        "\n\nFull conversation history:\n" + history


def apply_tau_curator_response(native, playbook, next_id, response):
    """Native core validation/application: no AppWorld section whitelist."""
    record = {"status": None, "operations_proposed": None, "operations_applied": [],
              "error": None, "next_global_id_before": next_id}
    try:
        info = native._extract_and_validate_operations(None, response)
        operations = info["operations"]
        record["operations_proposed"] = operations
        updated, new_id = native.apply_curator_operations(playbook, operations, next_id)
        record.update(status="applied", operations_applied=operations, next_global_id_after=new_id)
        return updated, new_id, record
    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        record.update(status="skipped_invalid_json", error=f"{type(exc).__name__}: {exc}")
    except Exception as exc:
        record.update(status="skipped_operation_error", error=f"{type(exc).__name__}: {exc}")
    return playbook, next_id, record


def declined_call_record(next_id, refused):
    """a step whose reflector or curator call the provider still declined after the gateway's
    retries is skipped like a native skipped_invalid_json step: no operation, playbook unchanged."""
    return {"status": "skipped_provider_refusal", "operations_proposed": None, "operations_applied": [],
            "error": f"{type(refused).__name__}: {refused}", "next_global_id_before": next_id,
            "refused_role": refused.role}


def normalize_non_tau_empty_playbook(benchmark, playbook, accepted):
    """Use accepted header-only initialization, never add seed advice.

    The literal display sentinel is not a valid input to the pinned AppWorld
    section parser: its non-header line indexes an uninitialized 'general'
    section. Preserve every actual existing playbook byte-for-byte.
    """
    if benchmark == "TAU2T" or playbook.strip() not in ("", "(empty)"):
        return playbook
    accepted = Path(accepted)
    if benchmark in ("APPW", "TB21"):
        # This accepted empty file has the AppWorld headings but deliberately
        # omits the manually authored bullets in AppWorld's bundled seed.
        path = accepted / "appworld.txt"
    elif benchmark in ("SCIW", "scienceworld"):
        path = accepted / "scienceworld.txt"
    else:
        raise ValueError("Unsupported ACE empty-playbook benchmark: " + benchmark)
    initial = path.read_text()
    nonempty = [line.strip() for line in initial.splitlines() if line.strip()]
    if not nonempty or any(not line.startswith("## ") for line in nonempty):
        raise ValueError("Accepted empty playbook must contain section headings only")
    return initial


def establish_native_seed(ctx, playbook):
    """Persist the exact playbook ACE evaluates first as its method-native seed.

    Every return without a completed curation and every runner seed fallback
    (ctx.native_seed) deploys these bytes. Deterministic: an existing file from
    an earlier attempt of the same run must be byte-identical.
    """
    path = ctx.output / NATIVE_SEED_NAME
    if path.exists():
        if path.read_text() != playbook:
            raise MethodFailure("Existing native seed differs from the deterministic initialization")
    else:
        temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
        temporary.write_text(playbook)
        os.replace(temporary, path)
    ctx.native_seed = path
    return path


def run(ctx):
    # Recorded before anything can fail, so a fallback that precedes the native
    # seed stays visibly the configured sentinel, never mislabelled as native.
    accepted = Path(__file__).parent / "ace"
    from .ace import ace_playbook as native_playbook
    from .ace.ace_playbook import apply_curator_response, get_next_global_id
    tau_native = None
    if ctx.cfg["benchmark"] == "TAU2T":
        from .ace import tau_playbook as tau_native
        get_next_global_id = tau_native.get_next_global_id
    if ctx.cfg["benchmark"] in ("SCIW", "scienceworld"):
        # The accepted ScienceWorld port renames exactly two domain-specific
        # sections. Read its extracted constant; preserve all native validation.
        native_playbook.ALLOWED_SECTIONS = set(json.loads(
            (Path(__file__).parent / "ace_assets/scienceworld_allowed_sections.json").read_text()))
    reflector_path = Path(ctx.cfg["reflector_template"])
    curator_path = Path(ctx.cfg["curator_template"])
    reflector = reflector_path.read_text()
    curator = curator_path.read_text()
    # Preserve the already accepted concise-rationale prompt profile. No
    # historical provider refusal is retried or obfuscated by this runner.
    forbidden = "your chain of thought / reasoning / thinking process"
    if forbidden in (reflector + curator).lower():
        raise ValueError("Use the accepted concise-rationale no-GT profile")
    playbook = ctx.seed.read_text()
    if tau_native is not None and playbook.strip() in ("", "(empty)"):
        playbook = tau_native._initialize_empty_playbook(None)
    elif tau_native is None:
        playbook = normalize_non_tau_empty_playbook(ctx.cfg["benchmark"], playbook, accepted)
    native_seed = establish_native_seed(ctx, playbook)
    next_id = get_next_global_id(playbook)
    tasks = list(ctx.search)
    random.Random(ctx.random_seed).shuffle(tasks)
    incumbent = native_seed
    completed = 0
    stopped = False
    try:
        for epoch in range(ctx.profile["max_epochs"]):
            for current_step, task in enumerate(tasks, start=1):
                ctx.gate()
                step_dir = ctx.output / "steps" / f"{completed:06d}"
                step_dir.mkdir(parents=True, exist_ok=True)
                before = step_dir / "playbook_in.txt"
                before.write_text(playbook)
                outcome = ctx.evaluate(before, tasks=[task], kind="playbook")
                feedback = outcome.get("feedback", {})
                history = json.dumps(feedback, ensure_ascii=False)
                # Only public S trajectory plus aggregate official outcome.
                report = json.dumps({"official_score": outcome.get("official_score", outcome["score"]),
                                     "termination": outcome.get("termination")})
                question = outcome.get("task_description", "Search episode")
                bullets = playbook
                if tau_native is not None:
                    ids = [item["id"] for line in playbook.splitlines()
                           if (item := tau_native.parse_playbook_line(line))]
                    bullets = tau_native.extract_playbook_bullets(playbook, ids)
                reflection = response = refused = None
                try:
                    reflection = ctx.text(render_reflector(reflector, bullets, report, history, task=question),
                                          role="reflector", tag=f"ace_reflect_{completed}")
                except ProviderCallRefused as exc:
                    refused = exc  # no reflection: this step's curator call is skipped too
                if refused is None:
                    if tau_native is not None:
                        tags = tau_native._extract_bullet_tags(None, reflection, False)
                        if tags:
                            playbook = tau_native.update_bullet_counts(playbook, tags)
                    stats_native = tau_native or native_playbook
                    try:
                        response = ctx.text(render_curator(curator, reflection, playbook,
                            question, history, current_step=current_step, total_samples=len(tasks),
                            token_budget=ctx.cfg.get("playbook_token_budget", ctx.profile.get("playbook_token_budget", 80000)),
                            playbook_stats=stats_native.get_playbook_stats(playbook)),
                            role="curator", tag=f"ace_curate_{completed}")
                    except ProviderCallRefused as exc:
                        refused = exc
                if refused is not None:  # the playbook that would have been passed to apply
                    new_playbook, new_id, record = playbook, next_id, declined_call_record(next_id, refused)
                elif tau_native is None:
                    new_playbook, new_id, record = apply_curator_response(playbook, next_id, response)
                else:
                    new_playbook, new_id, record = apply_tau_curator_response(tau_native, playbook, next_id, response)
                incumbent = step_dir / "playbook_out.txt"
                incumbent.write_text(new_playbook)
                write_json(step_dir / "curation.json", {"epoch": epoch, "task": task, **record,
                    "reflection": reflection, "curator_response": response,
                    "before_sha256": digest(before), "after_sha256": digest(incumbent)})
                if refused is not None:
                    ctx.event("ace_step_skipped_provider_refusal", step=completed, role=refused.role)
                playbook, next_id = new_playbook, new_id
                completed += 1
    except BudgetStop:
        stopped = True
    return incumbent, {"native_completed_curation_steps": completed, "budget_stopped": stopped,
                       "nomination": "native last completed playbook; no score acceptance gate",
                       "native_seed": {"playbook": str(native_seed)}}
