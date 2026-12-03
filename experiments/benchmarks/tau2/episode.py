"""Telecom episodes using the official runner, evaluator and user simulator."""
import contextlib
import hashlib
import json
import re
import time
import traceback
from pathlib import Path

from .interface import DecisionFailure, public_trace, register_agent


class InvalidRequest(ValueError):
    pass

def _refusal_role(value):
    """Reporting role of a refused call: the executor, the fixed user simulator or the MIPRO bootstrap teacher."""
    if value == 'user_sim':
        return 'user_sim'
    return 'mipro_bootstrap_teacher' if isinstance(value, str) and 'bootstrap_teacher' in value else 'executor'

def _refusal_details(record, stop_reason=None):
    """Content-free gateway retry evidence of a refused call; never prompt or response text."""
    record = record if isinstance(record, dict) else {}
    return {'stop_reason': record.get('stop_reason') or stop_reason, 'attempts': record.get('refusal_attempt'),
            'memo_hit': bool(record.get('refusal_memo_hit')), 'request_sha256': record.get('request_sha256')}

def refusal_origin(exc, provider=None):
    """(refusing role, retry evidence or None) of a provider_refusal episode, from its exception chain."""
    pending, seen, texts = [exc], set(), []
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        if getattr(current, 'refusal_role', None) is not None:
            return _refusal_role(current.refusal_role), getattr(current, 'refusal', None)
        if type(current).__name__ == 'ModelRefusal' and getattr(current, 'role', None):
            return _refusal_role(current.role), {
                'stop_reason': getattr(current, 'stop_reason', None), 'attempts': getattr(current, 'attempts', None),
                'memo_hit': bool(getattr(current, 'memo_hit', False)),
                'request_sha256': getattr(current, 'request_sha256', None)}
        texts.append(str(current))
        pending.extend((current.__cause__, current.__context__))
    if getattr(provider, 'refusal_role', None) is not None:
        return provider.refusal_role, None
    match = _ROLE_TEXT.search(' '.join(texts))
    return (match.group(1) if match else None), None

def failure_status(exc):
    """Classify the real provider error even when litellm wraps it.

    Walk both links: litellm can retain DecisionFailure in __context__ while
    supplying an unrelated __cause__. Budget/refusal must never become a
    scored candidate failure, including when wrapped by a policy exception.
    """
    pending, chain, seen = [exc], [], set()
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        chain.append(current)
        pending.extend((current.__cause__, current.__context__))
    lowered = ' '.join(type(error).__name__ + ' ' + str(error) for error in chain).lower()
    if 'budgetexhausted' in lowered or 'budget exhausted' in lowered:
        return 'budget_exhausted'
    if 'refusal' in lowered or 'content_filter' in lowered:
        return 'provider_refusal'
    if any(isinstance(error, DecisionFailure) for error in chain):
        return 'candidate_failure'
    # Preserve the existing container-exit rule; Docker code 125 is infrastructure.
    if type(exc).__name__ == 'CandidateFailure' and 'code 125' not in lowered:
        return 'candidate_failure'
    return 'infrastructure_failure'

_ROLE_TEXT = re.compile(r'\brole=(executor|user_sim|mipro_bootstrap_teacher)\b')


def run_episode(request, *, check_request, gateway, task_file, register_code_agent, executor_decision=None):
    """The code-agent registrar supplies the sandbox and uses the telecom interface's
    message conversions for executor calls. Each native retry registers a fresh agent.
    """
    from .provider import install_provider
    from ...common.stacks import run_stack
    from .response_rules import (USER_SIM_EMPTY_EPISODE_RETRIES, USER_SIM_EMPTY_POLICY,
                                 context_window_termination, env_assertion_failure)

    phase, harness, manifest_sha, harness_sha = check_request(request)
    request = dict(request, phase=phase)
    out_dir = Path(request['output_dir']).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / 'result.json').exists():
        raise InvalidRequest('Episode output already exists; use a new episode_id/output_dir')
    from tau2.data_model.simulation import TextRunConfig
    from tau2.data_model.tasks import Task
    from tau2.evaluator.evaluator import EvaluationType
    from tau2.runner.batch import run_single_task
    from tau2.utils.llm_utils import llm_log_dir
    records = []
    provider = install_provider(request, gateway, records, executor_decision=executor_decision)
    task_json = next(t for t in json.loads(Path(task_file).read_text())
                     if t['id'] == request['task_id'])
    task = Task.model_validate(task_json)
    code_holder = []
    agent_name = (register_code_agent(harness, request, gateway, records, out_dir, code_holder)
                  if harness.get('kind') == 'code' else register_agent(harness))
    config = TextRunConfig(domain='telecom', task_split_name=None, task_ids=[task.id], num_trials=1,
                           agent=agent_name, llm_agent='telecom/executor', llm_args_agent={'num_retries': 0},
                           user='user_simulator', llm_user='telecom/user_sim', llm_args_user={'num_retries': 0},
                           max_steps=int(request.get('episode_max_steps', 200)), max_errors=10,
                           seed=int(request.get('seed', 0)), max_concurrency=1,
                           enforce_communication_protocol=False, timeout=None)
    opaque = 'tau_' + hashlib.sha256(task.id.encode()).hexdigest()[:16]
    result = {'benchmark': 'tau2_telecom', 'run_id': request['run_id'],
              'episode_id': request['episode_id'], 'task_id': task.id, 'opaque_task_id': opaque, 'phase': phase,
              'seed': request.get('seed', 0), 'manifest_sha256': manifest_sha, 'harness_sha256': harness_sha,
              'models': request['models'], 'native_score': None, 'status': 'started', 'task_failure': False}
    result['development_canary'] = bool(request.get('development_canary'))
    result['max_steps'] = config.max_steps
    start, cpu_start = time.monotonic(), time.process_time()
    token = llm_log_dir.set(None)
    stack = run_stack(request)
    attempts = 1 + (USER_SIM_EMPTY_EPISODE_RETRIES if stack in {"qwen", "gpt"} else 0)

    def execute_task(*args, **kwargs):
        with contextlib.ExitStack() as guards:
            if stack == "qwen":
                guards.enter_context(context_window_termination(provider))
                guards.enter_context(env_assertion_failure(result))
            return run_single_task(*args, **kwargs)

    try:
        policy = request.get('native_batch_retry') if phase == 'T' else None
        if policy is None:
            for attempt in range(attempts):
                provider.user_sim_retry_available, provider.user_sim_retry = attempt + 1 < attempts, None
                if attempts > 1:
                    result['episode_attempts'] = attempt + 1
                calls_before = len(records)
                try:
                    simulation = execute_task(config, task, seed=int(request.get('seed', 0)),
                                              evaluation_type=EvaluationType.ALL, save_dir=None)
                    break
                except Exception as exc:
                    if provider.user_sim_retry is None or attempt + 1 >= attempts:
                        raise
                    result.setdefault('episode_retries', []).append(dict(
                        provider.user_sim_retry, attempt=attempt + 1, model_calls=len(records) - calls_before,
                        error_type=type(exc).__name__, policy=USER_SIM_EMPTY_POLICY))
        else:
            from tau2.runner.progress import run_with_retry

            def native_execution(*args, **kwargs):
                provider.user_sim_retry_available, provider.user_sim_retry = False, None
                return execute_task(*args, **kwargs)
            simulation, native_attempts = run_native_batch_attempts(
                config, task, int(request.get('seed', 0)), policy, out_dir, records,
                code_holder, harness, request, gateway, native_execution, run_with_retry, register_code_agent)
            result['native_batch_retry'] = {'policy': policy, 'attempts': native_attempts}
        if simulation.reward_info is None:
            (out_dir / 'trusted_simulation.json').write_text(simulation.model_dump_json(indent=2))
            if policy is not None and native_attempts:
                result.update(native_attempts[-1].get('failure') or {
                    'status': 'infrastructure_failure', 'error_type': 'NativeRetryExhausted',
                    'error': 'Official native retry wrapper returned no reward'})
                result['termination'] = getattr(simulation.termination_reason, 'value', simulation.termination_reason)
                result['simulation_id'] = simulation.id
                return result
            raise RuntimeError('Official simulation returned no reward')
        termination = getattr(simulation.termination_reason, 'value', simulation.termination_reason)
        score = float(simulation.reward_info.reward)
        result.update(status='completed', native_score=score, completed=score >= 1.0,
                      termination=termination, message_count=len(simulation.messages), simulation_id=simulation.id)
        # Trusted full record is not included in the optimization-facing feedback.
        (out_dir / 'trusted_simulation.json').write_text(simulation.model_dump_json(indent=2))
        feedback = {'opaque_task_id': opaque, 'score': score, 'termination': termination, 'phase': phase}
        if phase == 'S':
            feedback['trajectory'] = public_trace(simulation.messages)
        else:
            feedback['trajectory_redacted'] = True
        (out_dir / 'public_feedback.json').write_text(json.dumps(feedback, indent=2) + '\n')
        result['public_feedback_path'] = str(out_dir / 'public_feedback.json')
    except Exception as exc:
        kind = type(exc).__name__
        result.update(status=failure_status(exc), error_type=kind, error=str(exc)[:1200])
        if result['status'] == 'provider_refusal':
            role, refusal = refusal_origin(exc, provider)
            result['refusal_role'] = role
            if refusal is not None:
                result['refusal'] = refusal
        elif getattr(exc, 'decision_failure', None):
            result['decision_failure'] = exc.decision_failure  # reporting only; the status rule is unchanged
        (out_dir / 'error.txt').write_text(traceback.format_exc())
    finally:
        llm_log_dir.reset(token)
        for proxy in code_holder:
            try:
                proxy.stop()
            except Exception as exc:
                result['sandbox_cleanup_error'] = str(exc)
            result['sandbox'] = {'counters': dict(proxy.counters), 'failure': proxy.failure}
        if stack in {"gpt", "qwen"}:
            result['empty_outputs'] = provider.empty_summary()
        if stack == "qwen":
            result['qwn_request_rules'] = provider.qwn_rules_summary()   # Qwen arm (REPLAY-VALID, CONTEXT-WINDOW)
        result.update(wall_s=time.monotonic() - start, cpu_s=time.process_time() - cpu_start,
                      model_calls=len(records), usage_records=records,
                      usage_totals={role: {'input_tokens': sum(int(r['usage'].get('input_tokens', r['usage'].get('prompt_tokens', 0)) or 0) for r in records if r['role'] == role),
                                          'output_tokens': sum(int(r['usage'].get('output_tokens', r['usage'].get('completion_tokens', 0)) or 0) for r in records if r['role'] == role),
                                          'calls': sum(r['role'] == role for r in records)} for role in ('executor', 'user_sim')})
        (out_dir / 'result.json').write_text(json.dumps(result, indent=2, default=str) + '\n')
    return result


def run_native_batch_attempts(config, task, seed, policy, out_dir, records,
                              holder, harness, request, gateway,
                              run_single_task, run_with_retry, register_code_agent):
    """Use the native retry allowance left for this task and seed, with a fresh code agent on retry."""
    from tau2.evaluator.evaluator import EvaluationType
    prior = policy['completed_attempts']
    attempts = []
    originals = {}

    def before_paid_call():
        if policy['hard_wall_epoch'] is not None and time.time() >= policy['hard_wall_epoch']:
            raise RuntimeError('Original native hard wall exhausted; no new model admission')

    # Keep the existing gateway budget and model gate. The clock guard also
    # applies within a long episode, before each actual provider admission.
    for name in ('converse', '_search_time_guard'):
        method = getattr(gateway, name, None)
        if method is not None:
            originals[name] = method
            def bounded(*args, _method=method, **kwargs):
                before_paid_call()
                return _method(*args, **kwargs)
            setattr(gateway, name, bounded)

    def execute():
        number = prior + len(attempts) + 1
        record = {'native_attempt': number, 'seed': seed,
                  'usage_record_start': len(records), 'started_epoch': time.time()}
        attempts.append(record)
        attempt_dir = out_dir / 'native_attempts' / f'attempt-{number}'
        attempt_dir.mkdir(parents=True)
        try:
            before_paid_call()
            if len(attempts) > 1 and harness.get('kind') == 'code':
                # Stop only the sandbox of an already returned native execution.
                # Preserve actual ledger settlement or uncertainty.
                for proxy in holder:
                    proxy.stop()
                holder.clear()
                config.agent = register_code_agent(
                    harness, request, gateway, records, attempt_dir, holder,
                    registration_suffix=f'_native_retry_{number}')
            simulation = run_single_task(config, task, seed=seed,
                                         evaluation_type=EvaluationType.ALL, save_dir=None)
            record['normal_return'] = True
            return simulation
        except Exception as exc:
            record['normal_return'] = False
            record['failure'] = {'status': failure_status(exc),
                                 'error_type': type(exc).__name__, 'error': str(exc)[:1200]}
            role, refusal = refusal_origin(exc)
            if record['failure']['status'] == 'provider_refusal':
                record['failure'].update(refusal_role=role, refusal=refusal)
            if getattr(exc, 'decision_failure', None):
                record['failure']['decision_failure'] = exc.decision_failure
            raise
        finally:
            record.update(usage_record_end=len(records), finished_epoch=time.time())
            record['sandboxes'] = [
                {'counters': dict(proxy.counters), 'failure': proxy.failure}
                for proxy in holder]

    try:
        simulation = run_with_retry(
            execute, task, trial=policy['trial'], seed=seed,
            max_retries=config.max_retries - prior,
            retry_delay=config.retry_delay, console_display=False)
        return simulation, attempts
    finally:
        for name, method in originals.items():
            setattr(gateway, name, method)
