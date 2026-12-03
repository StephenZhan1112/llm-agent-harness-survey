"""Telecom model roles and native tool-call conversion."""
import copy
import json
import time
from urllib.request import Request, urlopen
from .episode import InvalidRequest, _refusal_details, _refusal_role
from .interface import DecisionFailure
from .response_rules import (
    CONTEXT_WINDOW_POLICY,
    ContextWindowExceeded,
    EMPTY_OUTPUT_COUNTERS,
    EMPTY_OUTPUT_POLICY,
    EMPTY_OUTPUT_RESENDS,
    EMPTY_OUTPUT_RESEND_DELAYS_S,
    EMPTY_OUTPUT_ROLES,
    QWEN_REPLAY_STRIP_REASONING_MODELS,
    QWN_RULE_ERRORS_KEPT,
    REPLAY_STRIP_REASONING_MODELS,
    REPLAY_VALIDITY_POLICY,
    USER_SIM_EMPTY_EPISODE_RETRIES,
    USER_SIM_EMPTY_POLICY,
    UserSimEmptyRetry,
    _empty_resend_sleep,
    context_window_bound,
    declared_tool_names,
    empty_answer,
    empty_class,
    empty_output_policy_applies,
    native_model_id,
    provider_context_window,
    qwn_request_rules_apply,
    replay_valid_messages,
    tool_call_arguments_objects,
)

REFUSAL_STOP_REASONS = ('refusal', 'content_filtered', 'guardrail_intervened')


def refusal_failure(stop_reason, role, record=None):
    """An exhausted refusal ends the episode as an agent error (the decision-format-failure rule).

    The text keeps failure_status's provider_refusal classification and names the refusing role.
    """
    failure = DecisionFailure(f'provider_refusal: {stop_reason} role={role}')
    failure.refusal_role, failure.refusal = role, _refusal_details(record, stop_reason)
    return failure


def call_decision_rpc(url, payload, timeout):
    req = Request(url, data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
    with urlopen(req, timeout=timeout) as response:
        result = json.loads(response.read())
    if not isinstance(result, dict):
        raise DecisionFailure('Decision RPC response must be a JSON object')
    if 'ok' in result:
        if result.get('ok') is not True:
            failure = DecisionFailure(str(result.get('error', 'Decision RPC failed')))
            if result.get('error_type') == 'ModelRefusal':
                refusal = result.get('refusal') if isinstance(result.get('refusal'), dict) else {}
                failure.refusal_role = _refusal_role(refusal.get('role'))
                failure.refusal = ({key: refusal.get(key) for key in ('stop_reason', 'attempts', 'memo_hit',
                                                                       'request_sha256')} if refusal else None)
            raise failure
        result = result['result']
    if result.get('error'):
        raise DecisionFailure(str(result['error']))
    return result


def converse_to_openai(response):
    content = response.get('output', {}).get('message', {}).get('content', [])
    calls = []
    for block in content:
        if 'toolUse' in block:
            tool = block['toolUse']
            calls.append({'id': tool['toolUseId'], 'type': 'function',
                          'function': {'name': tool['name'], 'arguments': json.dumps(tool.get('input', {}))}})
    usage = response.get('usage', {})
    return {'content': ''.join(b.get('text', '') for b in content) or None, 'tool_calls': calls,
            'usage': {'input_tokens': usage.get('inputTokens', 0), 'output_tokens': usage.get('outputTokens', 0),
                      'cache_read_input_tokens': usage.get('cacheReadInputTokens', 0),
                      'cache_write_input_tokens': usage.get('cacheWriteInputTokens', 0)},
            'stop_reason': response.get('stopReason'), '_campaign': response.get('_campaign')}


SHAPE_MAX_BLOCKS, SHAPE_MAX_KEYS = 32, 8
SHAPE_BLOCK_FIELDS = ('keys', 'text_chars', 'text_blank', 'tool_fields', 'tool_id_present', 'tool_name_present',
                      'tool_input_present', 'unknown_member')


def _shape_name(value):
    """A protocol key name only if it is a short ASCII identifier; never free-form text."""
    ok = isinstance(value, str) and len(value) <= 64 and value.isascii() and value.isidentifier()
    return value if ok else '<invalid>'


def _shape_names(mapping):
    return sorted(_shape_name(key) for key in list(mapping)[:SHAPE_MAX_KEYS])


def converse_response_shape(response):
    """Fixed-schema, content-free structure of a raw Converse response (diagnostics only).

    Records counts, lengths, booleans and identifier-like protocol key names. It never
    copies text, tool names/IDs/arguments, reasoning, prompts or credentials.
    """
    output = response.get('output') if isinstance(response, dict) else None
    message = output.get('message') if isinstance(output, dict) else None
    content = message.get('content') if isinstance(message, dict) else None
    blocks = []
    for block in content[:SHAPE_MAX_BLOCKS] if isinstance(content, list) else []:
        entry = dict.fromkeys(SHAPE_BLOCK_FIELDS)
        if isinstance(block, dict):
            entry['keys'] = _shape_names(block)
            text, tool, unknown = block.get('text'), block.get('toolUse'), block.get('SDK_UNKNOWN_MEMBER')
            if isinstance(text, str):
                entry.update(text_chars=len(text), text_blank=not text.strip())
            if isinstance(tool, dict):
                entry.update(tool_fields=_shape_names(tool),
                             tool_id_present=isinstance(tool.get('toolUseId'), str) and bool(tool['toolUseId']),
                             tool_name_present=isinstance(tool.get('name'), str) and bool(tool['name']),
                             tool_input_present=isinstance(tool.get('input'), dict))
            if isinstance(unknown, dict):
                entry['unknown_member'] = _shape_name(unknown.get('name'))
        blocks.append(entry)
    return {'version': 1, 'message_present': isinstance(message, dict), 'content_is_list': isinstance(content, list),
            'block_count': len(content) if isinstance(content, list) else 0, 'blocks': blocks}


def install_provider(request, gateway, decisions, executor_decision=None):
    import litellm
    from litellm import CustomLLM
    from litellm.types.utils import ChatCompletionMessageToolCall, Function, Usage

    class TelecomProvider(CustomLLM):
        def __init__(self):
            super().__init__()
            self.replay = {}
            self.decision_counts = {'executor': 0, 'user_sim': 0}
            self.refusal_role = None
            self.empty_outputs = {r: dict.fromkeys(EMPTY_OUTPUT_COUNTERS, 0) for r in EMPTY_OUTPUT_ROLES}
            self.empty_guarded, self.health_errors = False, []
            # The episode loop sets retry availability before each attempt.
            self.user_sim_retry_available, self.user_sim_retry, self.user_sim_retries = False, None, 0
            # Qwen arm (REPLAY-VALID, CONTEXT-WINDOW): the tool-use ids replaced in replayed requests, per role; the
            # bound's anchors (exact input tokens by request-prefix digest) and the user simulator's output tokens by
            # replay key; why the simulation ended (None: it did not) and the step guard's signal.
            self.replay_changed = {r: {'tool_names': set(), 'tool_inputs': set()} for r in EMPTY_OUTPUT_ROLES}
            self.window_anchors = {r: {} for r in EMPTY_OUTPUT_ROLES}
            self.replay_output_tokens = {}
            self.window_stats = {'checked': 0, 'anchored': 0, 'max_bound_tokens': 0, 'max_input_tokens': 0,
                                 'min_slack': None, 'max_slack': None, 'bound_below_exact': 0}
            self.context_window, self.context_window_due, self.qwn_errors = None, None, []

        def user_sim_retry_due(self, role, result):
            """An empty user reply can restart the episode while a retry remains."""
            return (role == 'user_sim' and self.user_sim_retry_available and empty_answer(result)
                    and (result.get('stop_reason') if isinstance(result, dict) else None) not in REFUSAL_STOP_REASONS)

        def note_answer(self, role, path, result, *, resend, final, model_id):
            """Count resends and final answers by role."""
            try:
                counts = self.empty_outputs[role]
                stop = result.get('stop_reason') if isinstance(result, dict) else None
                empty = empty_answer(result) and stop not in REFUSAL_STOP_REASONS
                kind = empty_class(stop) if empty else None
                # Count exhaustion on the final episode attempt.
                exhausted = bool(final and empty) and not (final and self.user_sim_retry_due(role, result))
                counts['answers'] += 1
                counts['decisions'] += int(bool(final))
                counts['empty'] += int(empty)
                if empty:
                    counts['empty_' + kind] += 1
                counts['resent'] += int(not final)
                counts['exhausted'] += int(exhausted)
            except Exception as error:   # telemetry only: the episode outcome never depends on it
                if len(self.health_errors) < 5:
                    self.health_errors.append('%s: %s' % (type(error).__name__, str(error)[:200]))

        def empty_summary(self):
            return {'policy': EMPTY_OUTPUT_POLICY, 'resends_allowed': EMPTY_OUTPUT_RESENDS,
                    'guarded': self.empty_guarded, 'by_role': copy.deepcopy(self.empty_outputs),
                    'health_errors': list(self.health_errors),
                    'user_sim_episode_retry': {'policy': USER_SIM_EMPTY_POLICY,
                                               'retries_allowed': USER_SIM_EMPTY_EPISODE_RETRIES,
                                               'retried': self.user_sim_retries}}

        def note_qwn_error(self, where, error):
            """Qwen arm: a rule's own failure is recorded and the request goes out as built (never raises)."""
            if len(self.qwn_errors) < QWN_RULE_ERRORS_KEPT:
                self.qwn_errors.append('%s %s: %s' % (where, type(error).__name__, str(error)[:200]))

        def replay_valid(self, role, messages, tools):
            """REPLAY-VALID on this request's replayed messages; the indices of the messages it changed."""
            try:
                changed = replay_valid_messages(messages, declared_tool_names(tools))
            except Exception as error:
                self.note_qwn_error('replay_valid', error)
                return set()
            for kind in ('tool_names', 'tool_inputs'):
                self.replay_changed[role][kind].update(str(item) for item in changed[kind])
            return set(changed['messages'])

        def tau2_arguments_valid(self, role, result):
            """REPLAY-VALID: this answer's tool-call arguments as JSON objects for tau2 (never raises)."""
            try:
                self.replay_changed[role]['tool_inputs'].update(str(i) for i in tool_call_arguments_objects(result))
            except Exception as error:
                self.note_qwn_error('tau2_arguments', error)

        def window_bound(self, role, config, messages, tools, replay_keys, changed):
            """CONTEXT-WINDOW: the bound of this user-simulator request (None: the executor or an unknown model)."""
            if role != 'user_sim':
                return None
            try:
                window = context_window_bound(self.window_anchors[role], self.replay_output_tokens,
                                              config['model_id'], int(config.get('max_tokens', 4096)), tools,
                                              messages, replay_keys, changed)
            except Exception as error:   # never worse than before: the request goes out unbounded
                self.note_qwn_error('window_bound', error)
                return None
            if window is not None:
                stats = self.window_stats
                stats['checked'] += 1
                stats['anchored'] += int(window['anchored'])
                stats['max_bound_tokens'] = max(stats['max_bound_tokens'], window['bound_tokens'])
            return window

        def window_anchor(self, role, window, key, result):
            """CONTEXT-WINDOW after a user-simulator answer: its output tokens (what its replay may cost) and this
            request's exact input tokens (its anchor), with the bound's slack. Never raises."""
            if role != 'user_sim':
                return
            try:
                usage = result.get('usage') or {}
                self.replay_output_tokens[key] = int(usage.get('output_tokens') or 0)
                exact = sum(int(usage.get(name) or 0) for name in ('input_tokens', 'cache_read_input_tokens',
                                                                   'cache_write_input_tokens'))
                if window is None or exact <= 0:
                    return
                self.window_anchors[role][window['digest']] = exact
                stats, slack = self.window_stats, window['bound_tokens'] - exact
                stats['max_input_tokens'] = max(stats['max_input_tokens'], exact)
                stats['min_slack'] = slack if stats['min_slack'] is None else min(stats['min_slack'], slack)
                stats['max_slack'] = slack if stats['max_slack'] is None else max(stats['max_slack'], slack)
                stats['bound_below_exact'] += int(slack < 0)
            except Exception as error:
                self.note_qwn_error('window_anchor', error)

        def end_on_context_window(self, role, context, details):
            """CONTEXT-WINDOW: record why the simulation ends, signal the step guard, raise ContextWindowExceeded."""
            self.context_window = dict({k: v for k, v in details.items() if k != 'digest'},
                                       policy=CONTEXT_WINDOW_POLICY, role=role, step=context['step'])
            self.context_window_due = self.context_window
            raise ContextWindowExceeded('Qwen arm CONTEXT-WINDOW: the %s request does not fit the context window of '
                                        'its model (%s); the simulation ends with TerminationReason.'
                                        'CONTEXT_WINDOW_EXCEEDED' % (role, details.get('source')))

        def qwn_rules_summary(self):
            """result['qwn_request_rules']: counts and numbers only (never text, tool names or arguments)."""
            return {'replay_validity': {'policy': REPLAY_VALIDITY_POLICY, 'by_role': {
                        role: {kind: len(ids) for kind, ids in kinds.items()}
                        for role, kinds in self.replay_changed.items()}},
                    'context_window': {'policy': CONTEXT_WINDOW_POLICY, 'bound': dict(self.window_stats),
                                       'ended': copy.deepcopy(self.context_window)},
                    'errors': list(self.qwn_errors)}

        def completion(self, model, messages, api_base, custom_prompt_dict, model_response, print_verbose, encoding,
                       api_key, logging_obj, optional_params, acompletion=None, litellm_params=None,
                       logger_fn=None, headers=None, timeout=None, client=None):
            role = model.split('/')[-1]
            if role not in ('executor', 'user_sim'):
                raise InvalidRequest(f'Unexpected role: {role}')
            config = request['models'][role]
            context = {'run_id': request['run_id'], 'episode_id': request['episode_id'],
                       'phase': request['phase'], 'role': role, 'seed': request.get('seed', 0),
                       'step': self.decision_counts[role]}
            self.decision_counts[role] += 1
            payload = {'messages': copy.deepcopy(messages), 'tools': optional_params.get('tools') or [],
                       'context': context, 'model': config}
            started, response_shape = time.monotonic(), None
            guarded = empty_output_policy_applies(request, config['model_id'])
            self.empty_guarded = self.empty_guarded or guarded
            gateway_path, resend = False, 0
            if role == 'executor' and executor_decision is not None:
                result = executor_decision(payload)
            elif role == 'executor' and request.get('decision_rpc_url'):
                result = call_decision_rpc(request['decision_rpc_url'], payload, request.get('decision_timeout_s', 600))
            else:
                replay_messages = copy.deepcopy(messages)
                replay_keys = {}   # Qwen arm (CONTEXT-WINDOW): the replay key of each replayed message, by index
                for index, message in enumerate(replay_messages):
                    if message['role'] == 'assistant':
                        key = (role, message.get('content') or '', tuple(t['id'] for t in message.get('tool_calls') or []))
                        if key in self.replay:
                            message['content'] = copy.deepcopy(self.replay[key])
                            message.pop('tool_calls', None)
                            replay_keys[index] = key
                qwn_rules, window = qwn_request_rules_apply(request, config['model_id']), None
                if qwn_rules:   # Qwen arm (REPLAY-VALID, then CONTEXT-WINDOW's bound before anything is sent)
                    changed = self.replay_valid(role, replay_messages, optional_params.get('tools'))
                    window = self.window_bound(role, config, replay_messages, optional_params.get('tools'),
                                               replay_keys, changed)
                    if window is not None and window['bound_tokens'] > window['ceiling']:
                        self.end_on_context_window(role, context, dict(window, source='bound'))
                gateway_path = True
                while True:
                    attempt_started = time.monotonic()
                    try:
                        response = gateway.converse(
                            model_id=config['model_id'], role=role, messages=replay_messages,
                            tools=optional_params.get('tools'), tool_choice=optional_params.get('tool_choice'),
                            max_tokens=int(config.get('max_tokens', 4096)), temperature=config.get('temperature'),
                            seed=request.get('seed'), tag=f"{request['episode_id']}:{role}:{context['step']}"
                            + (f':empty_resend{resend}' if resend else ''),
                            episode_id=request['episode_id'], thinking=config.get('thinking'))
                    except Exception as error:
                        rejected = provider_context_window(error) if qwn_rules else None
                        if rejected is None:
                            raise
                        # Qwen arm (CONTEXT-WINDOW): the provider rejected this request for its context window.
                        self.end_on_context_window(role, context, dict(rejected, source='provider'))
                    response_shape = converse_response_shape(response)
                    result = converse_to_openai(response)
                    if not (guarded and resend < EMPTY_OUTPUT_RESENDS and empty_answer(result)
                            and result.get('stop_reason') not in REFUSAL_STOP_REASONS):
                        break
                    # Record the call before resending the same request.
                    self.note_answer(role, 'gateway', result, resend=resend, final=False, model_id=config['model_id'])
                    usage = result.get('usage') or {}
                    decisions.append({'role': role, 'step': context['step'], 'model_id': config['model_id'],
                                      'usage': usage, 'wall_s': time.monotonic() - attempt_started,
                                      'stop_reason': result.get('stop_reason'), '_campaign': result.get('_campaign'),
                                      'response_shape': response_shape,
                                      'empty_output': {'policy': EMPTY_OUTPUT_POLICY,
                                                       'class': empty_class(result.get('stop_reason')),
                                                       'resend_index': resend, 'final': False, 'resent': True}})
                    _empty_resend_sleep(EMPTY_OUTPUT_RESEND_DELAYS_S[resend])
                    resend += 1
                if guarded:
                    self.note_answer(role, 'gateway', result, resend=resend, final=True, model_id=config['model_id'])
                if qwn_rules:   # Qwen arm (REPLAY-VALID): every tool call's arguments reach tau2 as a JSON object
                    self.tau2_arguments_valid(role, result)
                key = (role, result.get('content') or '', tuple(t['id'] for t in result.get('tool_calls') or []))
                content = response.get('output', {}).get('message', {}).get('content', [])
                if native_model_id(config['model_id']) in REPLAY_STRIP_REASONING_MODELS | QWEN_REPLAY_STRIP_REASONING_MODELS:
                    content = [b for b in content if not (isinstance(b, dict) and 'reasoningContent' in b)]
                self.replay[key] = content
                if qwn_rules:   # Qwen arm (CONTEXT-WINDOW): this request's exact input and this answer's output
                    self.window_anchor(role, window, key, result)
            if not isinstance(result, dict):
                raise DecisionFailure('Executor decision must be a dictionary')
            usage = result.get('usage') or {}
            inp = int(usage.get('input_tokens', usage.get('prompt_tokens', 0)) or 0)
            outp = int(usage.get('output_tokens', usage.get('completion_tokens', 0)) or 0)
            physical = result.get('model_calls')
            if physical is not None:
                if not isinstance(physical, list):
                    raise DecisionFailure('Decision model_calls must be actual provider records')
                for record in physical:
                    decisions.append({'role': record.get('role', role), 'step': context['step'],
                                      'model_id': record.get('model_id', config['model_id']),
                                      'actor_role': role, 'generation_purpose': record.get('role', role),
                                      'usage': record['usage'], 'wall_s': record.get('latency_s'),
                                      'stop_reason': record.get('stop_reason'), '_campaign': record})
            else:
                decisions.append({'role': role, 'step': context['step'], 'model_id': config['model_id'],
                                  'usage': usage, 'wall_s': time.monotonic() - started,
                                  'stop_reason': result.get('stop_reason'), '_campaign': result.get('_campaign', result.get('record'))})
                if response_shape is not None:
                    decisions[-1]['response_shape'] = response_shape
                if guarded and gateway_path and (resend or empty_answer(result)) \
                        and result.get('stop_reason') not in REFUSAL_STOP_REASONS:
                    decisions[-1]['empty_output'] = {
                        'policy': EMPTY_OUTPUT_POLICY, 'resend_index': resend, 'final': True,
                        'class': empty_class(result.get('stop_reason')) if empty_answer(result) else None,
                        'exhausted': empty_answer(result) and not self.user_sim_retry_due(role, result)}
                    if self.user_sim_retry_due(role, result):
                        decisions[-1]['empty_output']['episode_retry'] = USER_SIM_EMPTY_POLICY
            if guarded and not gateway_path:
                self.note_answer(role, 'decision', result, resend=0, final=True, model_id=config['model_id'])
            if result.get('stop_reason') in REFUSAL_STOP_REASONS:
                self.refusal_role = role
                raise refusal_failure(result['stop_reason'], role, result.get('_campaign') or result.get('record'))
            if role == 'executor' and (executor_decision is not None or request.get('decision_rpc_url')):
                text = result.get('content')
                if not result.get('tool_calls') and not (isinstance(text, str) and text.strip()):
                    raise DecisionFailure('Executor decision has neither content nor tool_calls')
            if guarded and gateway_path and self.user_sim_retry_due(role, result):
                # Restart before passing an empty user message to the simulator.
                self.user_sim_retry = {'step': context['step'], 'resends': resend,
                                       'class': empty_class(result.get('stop_reason'))}
                self.user_sim_retries += 1
                raise UserSimEmptyRetry('User-simulator answer still empty after %d re-sends; the episode is run '
                                        'again (OpenAI arm EMPTY-2)' % resend)
            if guarded and gateway_path and role == 'executor' and empty_answer(result):
                # An exhausted empty executor answer is a scored decision-format failure.
                raise DecisionFailure('Executor answer has neither content nor tool_calls after %d re-sends '
                                      '(OpenAI arm EMPTY-1, stop_reason %s)' % (resend, result.get('stop_reason')))
            msg = model_response.choices[0].message
            msg.content = result.get('content') or None
            tool_calls = result.get('tool_calls') or []
            if tool_calls:
                msg.tool_calls = [ChatCompletionMessageToolCall(id=t['id'], type='function',
                                  function=Function(name=t['function']['name'], arguments=t['function']['arguments']))
                                  for t in tool_calls]
                model_response.choices[0].finish_reason = 'tool_calls'
            else:
                model_response.choices[0].finish_reason = 'length' if result.get('stop_reason') == 'max_tokens' else 'stop'
            model_response.usage = Usage(prompt_tokens=inp, completion_tokens=outp, total_tokens=inp + outp)
            model_response.model = config['model_id']
            model_response.created = int(time.time())
            return model_response

    provider = TelecomProvider()
    litellm.custom_provider_map = [{'provider': 'telecom', 'custom_handler': provider}]
    from litellm.utils import custom_llm_setup
    custom_llm_setup()
    return provider
