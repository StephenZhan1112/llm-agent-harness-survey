"""ScienceWorld interaction and scoring with an admitted task and an isolated world."""
import json
from pathlib import Path
import resource
import time
from .interface import messages_for, parse_action, optimization_projection
class RequestError(ValueError):
    pass

class WorldError(RuntimeError):
    pass

class DecisionFormatError(ValueError):
    """The executor's decision violates its declared structured-output contract."""

class DecisionRefused(RuntimeError):
    """the decision service's model call stayed refused after the gateway's retries."""

    def __init__(self, message, refusal=None):
        super().__init__(message)
        self.refusal = dict(refusal) if isinstance(refusal, dict) else {}

def _refusal_role(value):
    return 'mipro_bootstrap_teacher' if isinstance(value, str) and 'bootstrap_teacher' in value else 'executor'

def _refusal_details(stop_reason, attempts, memo_hit, request_sha256):
    """Content-free gateway retry evidence of a refused call, when the adapter has it."""
    if stop_reason is None and request_sha256 is None:
        return None
    return {'stop_reason': stop_reason, 'attempts': attempts, 'memo_hit': bool(memo_hit),
            'request_sha256': request_sha256}

def normalize_usage(usage):
    fields = {'input_tokens': ('input_tokens', 'inputTokens'), 'output_tokens': ('output_tokens', 'outputTokens'),
              'cache_read_input_tokens': ('cache_read_input_tokens', 'cacheReadInputTokens'),
              'cache_creation_input_tokens': ('cache_creation_input_tokens', 'cache_write_input_tokens', 'cacheWriteInputTokens')}
    return {name: next((int(usage[alias] or 0) for alias in aliases if alias in usage), 0)
            for name, aliases in fields.items()}

BASE_SYSTEM = '''You control an agent in ScienceWorld. Complete the given scientific task using the
environment's textual actions. Return exactly one action per turn as Action: <command>.
Use observations and the action templates to plan. Commands such as look around and inventory
are available. You may explore, take objects, move, inspect and interact with the environment.
Do not invent observations. No evaluator score or hidden solution is available.'''


def run_episode(request, *, validate_request, executor_decision, world_factory, run_program_episode):
    req = dict(request)
    validated = validate_request(req)
    if req['harness'].get('kind', 'text') != 'text' and executor_decision is None and not req.get('decision_rpc_url'):
        return run_program_episode(req, validated)
    # Request and split validation precede all model calls and world creation.
    if executor_decision is None:
        raise ValueError("A text harness requires an executor decision callback")
    decider = executor_decision
    output_dir = Path(req['output_dir']).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / 'request.json').write_text(json.dumps(req, indent=2) + '\n')
    start, cpu_start = time.monotonic(), time.process_time()
    child_cpu_start = resource.getrusage(resource.RUSAGE_CHILDREN)
    history, usages, call_details, last, world = [], [], [], {}, None
    status, termination, model_calls = 'valid_rollout', 'action_cap', 0
    refusal_role, refusal = 'executor', None
    result = {'schema': 'comparison.scienceworld.episode/1', 'episode_id': req['episode_id'],
              'run_id': req['run_id'], 'phase': req['phase'], 'task_type_name': req['task_type_name'],
              'variation_id': req['variation_id'], 'model': req['model'], 'limits': req['limits'], **validated}
    try:
        world = world_factory(req, validated['official_split'], output_dir)
        ready = world.ready
        last = ready
        result['versions'] = ready['versions']
        result['task_description'] = ready['task_description']
        result['initial_observation'] = ready['observation']
        with (output_dir / 'evaluator_events.jsonl').open('w') as evaluator, (output_dir / 'decisions.jsonl').open('w') as decisions:
            evaluator.write(json.dumps(ready) + '\n')
            for step in range(1, int(req['limits']['max_actions']) + 1):
                if time.monotonic() - start >= req['limits']['wall_timeout_s']:
                    termination = 'wall_timeout'
                    break
                if model_calls >= req['limits']['max_model_calls']:
                    termination = 'model_call_cap'
                    break
                context = {'episode_id': req['episode_id'], 'run_id': req['run_id'], 'phase': req['phase'],
                           'task_description': ready['task_description'], 'observation': last['observation'],
                           'initial_observation': ready['observation'], 'action_templates': ready['action_templates'],
                           'history': list(history), 'model': req['model'], 'step': step,
                           'limits': req['limits'], 'instructions': req['harness'].get('instructions', '')}
                context['system'] = BASE_SYSTEM + '\n\n' + context['instructions']
                context['messages'] = messages_for(context)
                response = decider(context)
                if not isinstance(response, dict):
                    raise ValueError('Decision hook must return a dict')
                call_records = response.get('model_calls')
                if call_records is None:
                    call_records = [response]
                if not isinstance(call_records, list):
                    raise ValueError('model_calls must be a list of actual call records')
                model_calls += len(call_records)
                for record in call_records:
                    if 'usage' not in record:
                        raise ValueError('Every actual model call must report provider usage')
                    usages.append(normalize_usage(record['usage']))
                    actual = record.get('_campaign') or record.get('record') or record
                    call_details.append({'role': actual.get('role', 'executor'),
                                         'model_id': actual.get('model_id', req['model']['model_id']),
                                         'actor_role': 'executor', 'generation_purpose': actual.get('role', 'executor'),
                                         'usage': normalize_usage(record['usage']), '_campaign': actual})
                decisions.write(json.dumps({'step': step, 'response': response}) + '\n')
                decisions.flush()
                if response.get('stop_reason') in ('refusal', 'guardrail_intervened', 'content_filtered'):
                    status, termination = 'provider_refusal', 'provider_refusal'
                    refused = call_details[-1]['_campaign'] if call_details else {}
                    refusal_role = _refusal_role(call_details[-1]['role'] if call_details else None)
                    refusal = _refusal_details(response.get('stop_reason'), refused.get('refusal_attempt'),
                                               refused.get('refusal_memo_hit'), refused.get('request_sha256'))
                    break
                if model_calls > req['limits']['max_model_calls']:
                    status, termination = 'deployment_failure', 'policy_model_call_cap_violation'
                    break
                # A paid decision may finish after the frozen episode deadline.
                # Preserve its usage/refusal/cap accounting, but do not submit a
                # new world action after expiry. Reuse ordinary wall-stop semantics.
                if time.monotonic() - start >= req['limits']['wall_timeout_s']:
                    termination = 'wall_timeout'
                    break
                action = parse_action(response)
                last = world.request('step', action=action)
                evaluator.write(json.dumps(last) + '\n')
                evaluator.flush()
                history.append({'step': step, 'action': action, 'content': response.get('content', ''),
                                'observation': last['observation'], 'done': last['done']})
                if last['done']:
                    termination = ('native_success' if last['score'] == 100 else 'native_failure'
                                   if last['score'] < 0 else 'native_step_limit')
                    break
    except Exception as exc:
        name = type(exc).__name__
        if name == 'BudgetExhausted':
            status, termination = 'budget_exhausted', 'budget_exhausted'
        elif isinstance(exc, DecisionRefused) or name == 'ModelRefusal':
            # the invalid-decision rule ends the episode; the hooks score it at the native floor.
            status, termination = 'provider_refusal', 'provider_refusal'
            source = exc.refusal if isinstance(exc, DecisionRefused) else {
                key: getattr(exc, key, None) for key in ('role', 'stop_reason', 'attempts', 'memo_hit', 'request_sha256')}
            refusal_role = _refusal_role(source.get('role'))
            refusal = _refusal_details(source.get('stop_reason'), source.get('attempts'), source.get('memo_hit'),
                                       source.get('request_sha256'))
        elif isinstance(exc, (WorldError, TimeoutError, OSError)):
            status, termination = 'infrastructure_error', 'world_or_transport_error'
        elif isinstance(exc, (ValueError, KeyError, TypeError)):
            status, termination = 'deployment_failure', 'invalid_policy_response'
        else:
            status, termination = 'infrastructure_error', 'model_or_runtime_error'
        result['error'] = name + ': ' + str(exc)
    finally:
        if world is not None:
            world.close()
    if status == 'valid_rollout' and not history:
        status, termination = 'deployment_failure', 'no_environment_interaction'
    native = last.get('score') if status == 'valid_rollout' else None
    total_usage = {key: sum(u[key] for u in usages) for key in normalize_usage({})}
    child_cpu_end = resource.getrusage(resource.RUSAGE_CHILDREN)
    child_cpu = child_cpu_end.ru_utime + child_cpu_end.ru_stime - child_cpu_start.ru_utime - child_cpu_start.ru_stime
    result.update(status=status, termination=termination, native_score=native,
                  score_scaled=None if native is None else native / 100.0,
                  native_score_if_any=last.get('score'), completed=native == 100,
                  steps=len(history), model_calls=model_calls, usage=total_usage, usage_records=call_details,
                  wall_seconds=time.monotonic() - start, cpu_seconds=time.process_time() - cpu_start + child_cpu,
                  cpu_measurement='parent_and_reaped_children; use one episode per process',
                  standardized_cost_usd=None, cost_source='shared_gateway_ledger',
                  trajectory=history, output_dir=str(output_dir))
    if status == 'provider_refusal':
        result['refusal_role'] = refusal_role
        if refusal is not None:
            result['refusal'] = refusal
    (output_dir / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    (output_dir / 'optimization_result.json').write_text(json.dumps(optimization_projection(result), indent=2) + '\n')
    return result
