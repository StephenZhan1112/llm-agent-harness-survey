from __future__ import annotations
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
from ...common.stacks import run_stack
from . import qwen_admission
from .context import BudgetStop, MethodFailure, write_json


def _package_copy(source, target):
    import shutil
    source = Path(source)
    if source.is_symlink() or not source.is_dir() or any(p.is_symlink() for p in source.rglob("*")):
        raise ValueError("MH requires a symlink-free native package seed")
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git"))

def normalized_mean(task_rewards):
    """Domain reward adapter: do not turn ScienceWorld partial credit into pass."""
    per = {k: sum(v) / len(v) if v else 0.0 for k, v in task_rewards.items()}
    values = [x for rows in task_rewards.values() for x in rows]
    return per, sum(values) / len(values) if values else 0.0

def audit_workspace(ws, before, candidate_dirs, pending):
    """Only new declared packages and the pending manifest are proposer output."""
    for rel, value in before.items():
        path = ws / rel
        if path.is_symlink() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != value:
            raise MethodFailure("Native proposer modified protected history: " + rel)
    for path in ws.rglob("*"):
        if path.is_symlink():
            raise MethodFailure("Native proposer introduced symlink")
        if not path.is_file() or str(path.relative_to(ws)) in before:
            continue
        if path != pending and not any(path.is_relative_to(d) for d in candidate_dirs):
            raise MethodFailure("Native proposer created a file outside candidates/pending: " + str(path.relative_to(ws)))

def scrub(value, aliases):
    """Replace canonical task IDs before ANY value reaches native search roles."""
    if isinstance(value, str):
        for canonical, public in sorted(aliases.items(), key=lambda kv: -len(kv[0])):
            value = value.replace(canonical, public)
        return value
    if isinstance(value, list):
        return [scrub(x, aliases) for x in value]
    if isinstance(value, dict):
        return {scrub(k, aliases): scrub(v, aliases) for k, v in value.items()
                if k not in {"result_path", "artifact_path", "task_id", "episode_id", "private_feedback"}}
    return value

def public_record(result, aliases):
    feedback = result.get("feedback", [])
    if isinstance(feedback, list):
        feedback = feedback[0] if feedback else {}
    row = (result.get("per_task") or [{}])[0]
    return scrub({"public_task": feedback.get("public_task", ""),
        "trajectory": feedback.get("trajectory", []), "score": result["score"],
        "native_score": row.get("native_score", result.get("official_score")),
        "status": row.get("status", result.get("status")),
        "termination": row.get("termination")}, aliases)

def run(ctx, native, propose_candidate):
    """The stack's restricted coding-agent callback runs the CLI with its native
    tool profile, model routing and workspace protections.
    """
    ws = ctx.output / "native_workspace"
    agents = ws / "agents"
    agents.mkdir(parents=True, exist_ok=False)
    _package_copy(ctx.seed, agents / "baseline")
    write_json(ws / "interface.json", {"benchmark": ctx.cfg["benchmark"],
        "contract": ctx.cfg["candidate_interface"], "fixed_executor": ctx.cfg["executor_model"]})
    native.EVOLVE_DIR, native.AGENTS_DIR = ws, agents
    native.BASELINES = [("baseline", "agents.baseline:AgentHarness")]
    native.BASELINE_AGENT_NAME = "baseline"
    native.MODEL = str(ctx.cfg["executor_model"])
    native.N_EVAL_TASKS = len(ctx.panel)
    aliases = {task: f"s{i:05d}" for i, task in enumerate(ctx.panel)}
    native.SMOKE_TEST_TASK = "s00000"
    native.compute_pass_rates = normalized_mean

    measured = {"baseline"}
    new_packages = set()

    def package(import_path):
        match = re.fullmatch(r"agents\.([a-z][a-z0-9_]{0,60}):AgentHarness", import_path)
        if not match:
            raise ValueError("Invalid native candidate reference")
        path = agents / match.group(1)
        if path.is_symlink() or not path.is_dir() or any(p.is_symlink() for p in path.rglob("*")):
            raise ValueError("Candidate package missing or contains symlinks")
        return path

    def public(result):
        return public_record(result, aliases)

    def evaluate_job(import_path, job_name, n_trials=2, n_concurrent=1):
        folder = native.JOBS_DIR / job_name
        folder.mkdir(parents=True, exist_ok=True)
        artifact = package(import_path)
        measured.add(artifact.name)
        write_json(folder / "config.json", {"model": native.MODEL, "n_attempts": n_trials})
        for task in ctx.panel:
            for trial in range(n_trials):
                target = folder / f"{aliases[task]}__{trial}"
                target.mkdir(exist_ok=True)
                if (target / "result.json").exists():
                    raise MethodFailure("Untrusted pre-existing measurement in fresh MH evaluation job")
                result = ctx.evaluate(artifact, tasks=[task], trial=trial, kind="package",
                    label=f"mh_{job_name}_{aliases[task]}_{trial}")
                row = (result.get("per_task") or [{}])[0]
                usage = row.get("usage") or {}
                write_json(target / "result.json", {"verifier_result": {"rewards": {"reward": result["score"]}},
                    "native_score": result.get("official_score"), "exception_info": None,
                    "agent_result": {"n_input_tokens": usage.get("input_tokens"),
                        "n_output_tokens": usage.get("output_tokens"), "n_cache_tokens": usage.get("cache_read_input_tokens"),
                        "cost_usd": result.get("cost"), "metadata": {"n_episodes": row.get("model_calls"), "api_request_times_msec": []}}})
                write_json(target / "public_trajectory.json", public(result))
        return folder, True

    def validate(name, import_path):
        try:
            candidate = package(import_path)
            for path in candidate.rglob("*.py"):
                ast.parse(path.read_text(), filename=str(path))
            return True  # no import here; actual import/construct occurs in sandbox smoke
        except (SyntaxError, ValueError, UnicodeError):
            return False

    def invalid(name, import_path):
        """Check the package declaration, syntax and telecom copy limits."""
        if name not in new_packages or import_path != f"agents.{name}:AgentHarness":
            return "not a package this session created, named agents.<name>:AgentHarness"
        candidate = package(import_path)
        for path in candidate.rglob("*.py"):
            ast.parse(path.read_text(), filename=str(path))
        if ctx.cfg["benchmark"] in {"TAU2T", "tau2"}:
            count = size = 0
            for directory, dirs, files in os.walk(candidate):
                dirs[:] = [d for d in dirs if d != "__pycache__"]
                if any(not re.match(r"^[A-Za-z0-9_][A-Za-z0-9_.\-]{0,127}$", n) for n in dirs + files) \
                        or any(n.endswith((".pyc", ".so")) for n in files):
                    return "a name or file type the TAU2T copy step refuses"
                count += len(files)
                size += sum(os.lstat(os.path.join(directory, n)).st_size for n in files)
            if not (candidate / "policy.py").is_file():
                return "no TAU2T entry policy.py"
            if count > 2000 or size > 16 * 1024 * 1024:
                return "over the TAU2T copy step's 2000 files or 16 MiB"
        return None

    def validate_qwen(name, import_path):
        try:
            why = invalid(name, import_path)
        except (SyntaxError, ValueError, UnicodeError, OSError) as error:
            why = "%s: %s" % (type(error).__name__, str(error)[:120])
        if why:   # an invalid candidate, as natively ("import FAIL"); the iteration goes on
            ctx.event("mh_candidate_invalid", name=str(name)[:80], import_path=str(import_path)[:80], reason=why)
        return why is None  # no import here; actual import/construct occurs in sandbox smoke

    def smoke(name, import_path, timeout=1800):
        result = ctx.evaluate(package(import_path), tasks=ctx.panel[:1], trial=0,
            kind="package", label=f"mh_smoke_{name}", stage="smoke")
        return not any(row.get("optimizer_failure_penalty", False) or row.get("status") in
                       {"candidate_failure", "deployment_failure", "invalid_candidate"}
                       for row in result.get("per_task", []))

    def prompt(iteration, n_trials):
        return (f"Run native Meta-Harness evolution iteration {iteration}. Inspect interface.json, agents/, "
            f"logs/campaign/frontier_val.json, logs/campaign/evolution_summary.jsonl and public trajectories in jobs/campaign/. "
            f"Choose promising parents from the complete history. Use Agent to delegate evidence analysis and implementation. "
            f"Create {ctx.profile['candidate_count']} new independent multi-file harness candidates in agents/<snake_case>/, "
            f"each implementing the complete interface in interface.json. Preserve current packages and logs. "
            "You may modify the full harness code, not merely an instruction string. No host execution or Bash is available; "
            "the outer loop syntax-checks, sandbox-smokes, and evaluates every valid package. "
            f"Each is evaluated on the same {len(ctx.panel)} public S tasks x {n_trials} trials. "
            "Generalize mechanisms from public trajectories; no task IDs, entities, answers, hidden grader access, "
            "credentials, model changes, cross-episode task-specific memory or refusal workarounds. "
            f"Write {native.PENDING_EVAL.relative_to(ws)} with JSON "
            '{"candidates":[{"name":"...","import_path":"agents.<name>:AgentHarness","hypothesis":"...","changes":"..."}]}. '
            "AgentHarness is a symbolic controller package reference; retain the actual benchmark-native entry point. "
            "If a provider or native tool safeguard refuses, stop; do not route around it.")

    def propose(task_prompt, iteration, timeout=2400):
        before = {str(p.relative_to(ws)): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in ws.rglob("*") if p.is_file()}
        before_agents = {p.name for p in agents.iterdir()}
        result = propose_candidate(ctx, ws, task_prompt, iteration, timeout)
        for rel, value in before.items():
            path = ws / rel
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != value:
                raise MethodFailure("Native proposer modified protected history: " + rel)
        # A denied operation returns a tool error to the coding agent.
        if result.exit_code != 0 or not native.PENDING_EVAL.is_file():
            return False
        pending = json.loads(native.PENDING_EVAL.read_text())
        candidates = pending.get("candidates", [])
        if len(candidates) != ctx.profile["candidate_count"]:
            raise MethodFailure("Native proposer did not supply the frozen candidate count")
        for c in candidates:
            if c["name"] in before_agents or c["import_path"] != f"agents.{c['name']}:AgentHarness":
                raise MethodFailure("Invalid candidate identity")
            package(c["import_path"])
        allowed_dirs = [agents / c["name"] for c in candidates]
        audit_workspace(ws, before, allowed_dirs, native.PENDING_EVAL)
        return True

    def propose_qwen(task_prompt, iteration, timeout=2400):
        qwen_admission.assert_workspace_clean(ws, pending=native.PENDING_EVAL, agents_dir=agents)
        unmeasured = [p for p in agents.iterdir() if p.name not in measured and p.is_dir()]
        before = {str(p.relative_to(ws)): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in ws.rglob("*") if p.is_file() and not any(p.is_relative_to(d) for d in unmeasured)}
        before_agents = {p.name for p in agents.iterdir()}
        try:
            result = qwen_admission.propose_in_workspace(
                propose_candidate, ctx, ws, task_prompt, iteration, timeout,
                pending=native.PENDING_EVAL, agents_dir=agents, measured=measured)
        except qwen_admission.MeasuredPackageMutation:
            return False
        except qwen_admission.StrayEntriesRejected:
            result = None
        for rel, value in before.items():
            path = ws / rel
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != value:
                raise MethodFailure("Native proposer modified protected history: " + rel)
        if result is None:   # no candidate of that session is read (natively the proposer returned none); the run goes on
            ctx.event("mh_proposer_iteration_rejected", iteration=iteration, reason="workspace_stray_entries")
            return False
        if result.exit_code != 0 or not native.PENDING_EVAL.is_file():
            return False
        candidates = qwen_admission.read_candidates(native.PENDING_EVAL)
        if candidates is None:
            ctx.event("mh_proposer_iteration_rejected", iteration=iteration, reason="invalid_pending_manifest")
            return False
        for c in candidates:
            if isinstance(c, dict) and isinstance(c.get("import_path"), str) and ":" in c["import_path"]:
                module, class_part = c["import_path"].rsplit(":", 1)
                if class_part != "AgentHarness":
                    ctx.event("mh_candidate_class_part_normalized", iteration=iteration, name=str(c.get("name"))[:80],
                              module=module[:80], class_part=class_part[:80])
                c["import_path"] = f"{module}:AgentHarness"
        allowed_dirs = [p for p in agents.iterdir() if p.name not in before_agents and p.is_dir()]
        new_packages.clear()
        new_packages.update(p.name for p in allowed_dirs)
        allowed_dirs += unmeasured
        audit_workspace(ws, before, allowed_dirs, native.PENDING_EVAL)
        return True

    if run_stack(ctx.cfg) == "qwen":
        validate, propose = validate_qwen, propose_qwen

    native.harbor_run, native.validate_candidate, native.smoke_test = evaluate_job, validate, smoke
    native.render_task_prompt, native.propose_claude = prompt, propose
    stopped = False
    args = argparse.Namespace(run_name="campaign", fresh=False, skip_baseline=False,
        iterations=ctx.profile["max_iterations"], trials=ctx.profile["n_trials"],
        concurrent=ctx.profile.get("eval_parallel", 1), propose_timeout=ctx.profile.get("propose_timeout", 3600),
        skip_smoke=False, full_eval=False)
    try:
        native.run_evolve(args)
    except BudgetStop:
        stopped = True
    frontier = json.loads(native.FRONTIER_VAL.read_text()) if native.FRONTIER_VAL.exists() else {}
    best = frontier.get("_best", {}).get("agent", "baseline")
    return agents / best, {"budget_stopped": stopped, "native_iterations": native.count_iterations(),
        "native_frontier": frontier, "nomination": "native strict search frontier; stable first-on-tie"}
