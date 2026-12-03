"""Model-response retries, replay and termination rules for telecom episodes."""
import contextlib
import copy
import hashlib
import json
import re
import time

from ...common.stacks import run_stack

OPENAI_MODEL_PREFIXES = ('global.openai.', 'us.openai.', 'openai.', 'gpt-')
REPLAY_STRIP_REASONING_MODELS = frozenset({'global.openai.gpt-5.6-luna', 'global.openai.gpt-5.6-terra',
                                           'global.openai.gpt-5.6-sol'})
QWEN_REPLAY_STRIP_REASONING_MODELS = frozenset({'qwen.qwen3-next-80b-a3b', 'qwen.qwen3-vl-235b-a22b',
                                                'qwen.qwen3-32b-v1:0'})
QWEN_MODEL_PREFIXES = ('qwen.', 'us.qwen.', 'global.qwen.', 'qwen3-')
EMPTY_OUTPUT_POLICY = 'oai_empty_output_resend2_v1'
EMPTY_OUTPUT_RESENDS = 2
EMPTY_OUTPUT_RESEND_DELAYS_S = (1.0, 2.0)
EMPTY_OUTPUT_ROLES = ('executor', 'user_sim')
EMPTY_OUTPUT_COUNTERS = ('answers', 'decisions', 'empty', 'empty_max_tokens', 'empty_end_turn', 'empty_other',
                         'resent', 'exhausted')
_empty_resend_sleep = time.sleep   # tests replace it
USER_SIM_EMPTY_POLICY = 'oai_usersim_empty_episode_retry3_v1'
USER_SIM_EMPTY_EPISODE_RETRIES = 3
REPLAY_VALIDITY_POLICY = 'qwn_tau2_replay_valid_tool_use_v1'
CONTEXT_WINDOW_POLICY = 'qwn_tau2_context_window_termination_v1'
TOOL_NAME_RE = re.compile(r'[a-zA-Z0-9_-]{1,64}')   # Converse ToolName: min 1, max 64, pattern [a-zA-Z0-9_-]+
TOOL_NAME_OTHER = re.compile(r'[^a-zA-Z0-9_-]')
TOOL_NAME_MAX = 64
TOOL_NAME_SUFFIX = '_invalid_name'
TOOL_NAME_EMPTY = 'invalid_tool_name'
TOOL_INPUT_PLACEHOLDER_KEY = 'invalid_tool_input'
QWEN_USER_SIM_CONTEXT_TOKENS = {'qwen.qwen3-32b-v1:0': 32768, 'qwen.qwen3-next-80b-a3b': 262144}
CONTEXT_WINDOW_MESSAGE_ALLOWANCE = 32
CONTEXT_WINDOW_UNANCHORED_ALLOWANCE = 512
CONTEXT_WINDOW_MESSAGE = re.compile(r'maximum context length is (\d+) tokens\. However, you requested (\d+) '
                                    r'output tokens and your prompt contains at least (\d+) input tokens')
QWN_RULE_ERRORS_KEPT = 5


def qwn_request_rules_apply(request, model_id):
    """Apply replay and context rules only to a Qwen run using a Qwen model."""
    return (run_stack(request) == "qwen"
            and str(model_id).startswith(QWEN_MODEL_PREFIXES))


def valid_tool_name(name):
    return isinstance(name, str) and TOOL_NAME_RE.fullmatch(name) is not None


def placeholder_tool_name(name, declared=()):
    """The deterministic valid stand-in of an invalid tool name: never a declared tool, never lower-cased."""
    text = TOOL_NAME_OTHER.sub('_', name if isinstance(name, str) else '')[:TOOL_NAME_MAX]
    if not text:
        return TOOL_NAME_EMPTY
    if text in declared:
        text = text[:TOOL_NAME_MAX - len(TOOL_NAME_SUFFIX)] + TOOL_NAME_SUFFIX
    return text


def valid_tool_input(value):
    """A Converse toolUse input: a JSON object whose keys, at every depth, are non-empty strings (finite numbers)."""
    if not isinstance(value, dict):
        return False
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            for key, child in item.items():
                if not isinstance(key, str) or not key:
                    return False
                stack.append(child)
        elif isinstance(item, (list, tuple)):
            stack.extend(item)
        elif isinstance(item, float) and (item != item or item in (float('inf'), float('-inf'))):
            return False
    return True


def placeholder_tool_input(value):
    """The deterministic valid stand-in of an invalid tool input: {TOOL_INPUT_PLACEHOLDER_KEY: its JSON text}."""
    try:
        text = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError, RecursionError):
        text = repr(value)
    return {TOOL_INPUT_PLACEHOLDER_KEY: text}


def tool_call_arguments_objects(result):
    """REPLAY-VALID for tau2: every tool call of an answer (converse_to_openai form) carries its arguments as a JSON
    object, which tau2's ToolCall needs; an input that is not one becomes the placeholder dict. The changed ids."""
    changed = []
    for call in (result.get('tool_calls') or []) if isinstance(result, dict) else ():
        function = call.get('function') if isinstance(call, dict) else None
        if not isinstance(function, dict):
            continue
        try:
            parsed = json.loads(function.get('arguments') or 'null')
        except (TypeError, ValueError):
            parsed = function.get('arguments')
        if not isinstance(parsed, dict):
            function['arguments'] = json.dumps(placeholder_tool_input(parsed))
            changed.append(call.get('id'))
    return changed


def declared_tool_names(tools):
    """The tool names a request declares (OpenAI function form or Converse toolSpec)."""
    names = set()
    for tool in tools or ():
        if not isinstance(tool, dict):
            continue
        spec = tool.get('function') if isinstance(tool.get('function'), dict) else tool.get('toolSpec', tool)
        if isinstance(spec, dict) and isinstance(spec.get('name'), str):
            names.add(spec['name'])
    return names


def replay_valid_messages(messages, declared=()):
    """REPLAY-VALID, in place, on a request's replayed messages (OpenAI form; a replayed answer's content is its raw
    Converse blocks): {'tool_names': [tool-use ids], 'tool_inputs': [tool-use ids], 'messages': [indices]} replaced."""
    changed = {'tool_names': [], 'tool_inputs': [], 'messages': []}
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or message.get('role') != 'assistant':
            continue
        touched = False
        content = message.get('content')
        for position, block in enumerate(content if isinstance(content, list) else ()):
            tool = block.get('toolUse') if isinstance(block, dict) else None
            if not isinstance(tool, dict):
                continue
            fixed = dict(tool)
            if not valid_tool_name(tool.get('name')):
                fixed['name'] = placeholder_tool_name(tool.get('name'), declared)
                changed['tool_names'].append(tool.get('toolUseId'))
            if not valid_tool_input(tool.get('input')):
                fixed['input'] = placeholder_tool_input(tool.get('input'))
                changed['tool_inputs'].append(tool.get('toolUseId'))
            if len(fixed) != len(tool) or any(fixed[k] is not tool.get(k) for k in fixed):
                content[position] = dict(block, toolUse=fixed)
                touched = True
        for call in message.get('tool_calls') or ():
            function = call.get('function') if isinstance(call, dict) else None
            if not isinstance(function, dict):
                continue
            if not valid_tool_name(function.get('name')):
                function['name'] = placeholder_tool_name(function.get('name'), declared)
                if 'name' in call:
                    call['name'] = function['name']
                changed['tool_names'].append(call.get('id'))
                touched = True
            arguments = function.get('arguments', '{}')
            try:
                parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
            except ValueError:
                parsed = arguments
            if not valid_tool_input(parsed):
                function['arguments'] = json.dumps(placeholder_tool_input(parsed))
                changed['tool_inputs'].append(call.get('id'))
                touched = True
        if touched:
            changed['messages'].append(index)
    return changed


def provider_context_window(error):
    """The numbers of a provider rejection for the context window (a Converse ValidationException carrying the
    model's context-length message), else None."""
    response = getattr(error, 'response', None)
    details = response.get('Error') if isinstance(response, dict) else None
    if not isinstance(details, dict) or details.get('Code') != 'ValidationException':
        return None
    match = CONTEXT_WINDOW_MESSAGE.search(str(details.get('Message') or ''))
    if match is None:
        return None
    return {'context_tokens': int(match.group(1)), 'requested_output_tokens': int(match.group(2)),
            'prompt_tokens_at_least': int(match.group(3))}


def _canonical_text(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), default=str)


def _json_bytes(value):
    return len(json.dumps(value, ensure_ascii=False, default=str).encode('utf-8', 'surrogatepass'))


def request_prefix_digests(tools, messages):
    """[d0, ..., dn]: d0 binds the tool list, dk the tool list and the first k messages (a hash chain)."""
    digest = hashlib.sha256(_canonical_text(tools or []).encode('utf-8', 'surrogatepass')).hexdigest()
    chain = [digest]
    for message in messages:
        digest = hashlib.sha256((digest + _canonical_text(message)).encode('utf-8', 'surrogatepass')).hexdigest()
        chain.append(digest)
    return chain


def context_window_bound(anchors, output_tokens, model_id, max_tokens, tools, messages, replay_keys=None, changed=()):
    """CONTEXT-WINDOW: an upper bound of the input tokens of a user-simulator request, or None (no known window).

    anchors maps the prefix digest of every earlier completed request of the episode (request_prefix_digests) to its
    exact input tokens. The bound starts from the longest such request that this one extends, or, unanchored, from
    the UTF-8 JSON bytes of the tool list plus CONTEXT_WINDOW_UNANCHORED_ALLOWANCE; it adds, for every further
    message, CONTEXT_WINDOW_MESSAGE_ALLOWANCE and either the recorded output tokens of the answer it replays
    unchanged (output_tokens[replay key]) or its UTF-8 JSON bytes. Qwen's tokenizer is byte-level BPE: a text never
    has more tokens than bytes. The request may be sent only while bound_tokens <= ceiling (window - maxTokens)."""
    window = QWEN_USER_SIM_CONTEXT_TOKENS.get(native_model_id(model_id))
    if window is None:
        return None
    replay_keys = replay_keys or {}
    chain = request_prefix_digests(tools, messages)
    anchored = next((k for k in range(len(messages), 0, -1) if chain[k] in anchors), None)
    if anchored is None:
        start, base = 0, _json_bytes(tools or []) + CONTEXT_WINDOW_UNANCHORED_ALLOWANCE
    else:
        start, base = anchored, int(anchors[chain[anchored]])
    added = 0
    for index in range(start, len(messages)):
        key = replay_keys.get(index)
        if key is not None and index not in changed and int(output_tokens.get(key) or 0) > 0:
            added += int(output_tokens[key]) + CONTEXT_WINDOW_MESSAGE_ALLOWANCE
        else:
            added += _json_bytes(messages[index]) + CONTEXT_WINDOW_MESSAGE_ALLOWANCE
    return {'bound_tokens': base + added, 'ceiling': window - int(max_tokens), 'window_tokens': window,
            'max_tokens': int(max_tokens), 'anchored': anchored is not None, 'anchor_messages': anchored or 0,
            'anchor_input_tokens': base if anchored is not None else None, 'appended_messages': len(messages) - start,
            'digest': chain[-1]}


@contextlib.contextmanager
def context_window_termination(provider):
    """CONTEXT-WINDOW in tau2's half-duplex Orchestrator while run_single_task runs: a step whose model call raised
    ContextWindowExceeded ends the simulation with TerminationReason.CONTEXT_WINDOW_EXCEEDED, as _check_termination
    ends it at max_steps (the trajectory so far is kept and evaluated); any other exception propagates unchanged."""
    guard = None
    try:
        from tau2.data_model.simulation import TerminationReason
        from tau2.orchestrator.orchestrator import Orchestrator
        guard = (TerminationReason.CONTEXT_WINDOW_EXCEEDED, Orchestrator, Orchestrator.__dict__['step'])
    except (ImportError, AttributeError, KeyError):   # a stand-in tau2 (the stub tests): nothing to guard
        pass
    if guard is None:   # outside the except clause: an exception of the body keeps its own context chain
        yield
        return
    reason, Orchestrator, original = guard

    def step(self):
        provider.context_window_due = None
        try:
            return original(self)
        except Exception:
            if provider.context_window_due is None:
                raise
            provider.context_window_due = None
            self.done = True
            self.termination_reason = reason

    Orchestrator.step = step
    try:
        yield
    finally:
        Orchestrator.step = original


ENV_ASSERTION_POLICY = 'qwn_tau2_env_assertion_exception_failed_v1'


@contextlib.contextmanager
def env_assertion_failure(result):
    """A telecom evaluation assertion that raises in non-raising mode counts as failed."""
    try:
        from tau2.environment.environment import Environment
        original = Environment.__dict__['run_env_assertion']
    except (ImportError, AttributeError, KeyError):   # a stand-in tau2 (the stub tests): nothing to guard
        original = None
    if original is None:   # outside the except clause: an exception of the body keeps its own context chain
        yield
        return

    def run_env_assertion(self, assertion, raise_assertion_error=True):
        if raise_assertion_error:
            return original(self, assertion, raise_assertion_error)
        try:
            return original(self, assertion, raise_assertion_error)
        except Exception as error:
            result.setdefault('qwn_env_assertion_errors', []).append(
                {'policy': ENV_ASSERTION_POLICY, 'func_name': str(getattr(assertion, 'func_name', ''))[:80],
                 'error_type': type(error).__name__, 'error': str(error)[:300]})
            return False

    Environment.run_env_assertion = run_env_assertion
    try:
        yield
    finally:
        Environment.run_env_assertion = original


def empty_answer(result):
    """An answer with no tool call and no non-blank visible text (the decision path's test)."""
    result = result if isinstance(result, dict) else {}
    text = result.get('content')
    return not result.get('tool_calls') and not (isinstance(text, str) and text.strip())


def empty_class(stop_reason):
    """max_tokens (the reasoning used the output budget), end_turn, or other."""
    return 'max_tokens' if stop_reason == 'max_tokens' else 'end_turn' if stop_reason == 'end_turn' else 'other'


def empty_output_policy_applies(request, model_id):
    if run_stack(request) == "qwen":
        return str(model_id).startswith(QWEN_MODEL_PREFIXES)   # the fallback user simulator is a Qwen id too
    return (run_stack(request) == "gpt"
            and str(model_id).startswith(OPENAI_MODEL_PREFIXES))


class UserSimEmptyRetry(RuntimeError):
    """OpenAI arm (EMPTY-2): the user simulator's answer is still empty after the re-sends; run the episode again."""


class ContextWindowExceeded(RuntimeError):
    """Qwen arm (CONTEXT-WINDOW): a text-path request does not fit its model's context window; the step guard
    (context_window_termination) ends the simulation with TerminationReason.CONTEXT_WINDOW_EXCEEDED."""

def native_model_id(model_id):
    name = str(model_id)
    if name.startswith("gpt-"):
        return "global.openai." + name
    if name.startswith("qwen3-"):
        return "qwen." + ("qwen3-32b-v1:0" if name == "qwen3-32b" else name)
    return name
