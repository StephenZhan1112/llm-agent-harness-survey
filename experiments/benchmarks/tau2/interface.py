import hashlib
import json
REFERENCE_INSTRUCTIONS = '''You are a customer service agent that helps the user according to the <policy> provided below.
In each turn you can either:
- Send a message to the user.
- Make a tool call.
You cannot do both at the same time.

Try to be helpful and always follow the policy. Always make sure you generate valid JSON only.'''

class DecisionFailure(RuntimeError):
    pass

def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def public_trace(messages):
    from tau2.data_model.message import AssistantMessage, ToolMessage, UserMessage
    out = []
    for msg in messages:
        if isinstance(msg, AssistantMessage):
            if msg.content:
                out.append({'speaker': 'agent', 'text': msg.content})
            for tool in msg.tool_calls or []:
                out.append({'speaker': 'agent_tool_call', 'tool': tool.name, 'arguments': tool.arguments})
        elif isinstance(msg, UserMessage):
            if not msg.is_tool_call() and msg.content:
                out.append({'speaker': 'customer', 'text': msg.content})
        elif isinstance(msg, ToolMessage) and msg.requestor == 'assistant':
            out.append({'speaker': 'agent_tool_result', 'text': msg.content, 'error': bool(msg.error)})
    return out

def register_agent(harness):
    from tau2.agent.llm_agent import LLMAgent, SYSTEM_PROMPT
    from tau2.registry import registry
    instructions = harness.get('instructions', REFERENCE_INSTRUCTIONS)
    if harness.get('playbook'):
        instructions += '\n\nExperience playbook:\n' + harness['playbook']
    # Native DSPy demos belong to the injected decision predictor, never this prompt.
    if harness.get('demonstrations'):
        instructions += '\n\nDemonstrations:\n' + json.dumps(harness['demonstrations'], ensure_ascii=False)
    class InstructionAgent(LLMAgent):
        @property
        def system_prompt(self):
            return SYSTEM_PROMPT.format(domain_policy=self.domain_policy, agent_instruction=instructions)

        def generate_next_message(self, message, state):
            agent_msg, state = super().generate_next_message(message, state)
            # Adapter v2: a turn with neither content nor tool calls is the policy's invalid decision (agent error,
            # reward 0). tau2's own AssistantMessage.validate() test, applied before orchestrator.py:861 raises it
            # as a bare ValueError (a non-score infrastructure_failure). User-simulator turns never come here.
            if not (agent_msg.has_content() or agent_msg.is_tool_call()):
                failure = DecisionFailure('Executor decision has neither content nor tool_calls')
                failure.decision_failure = 'empty_agent_message'
                raise failure
            return agent_msg, state
    name = 'comparison_' + canonical_hash(harness)[:24]
    def factory(tools, domain_policy, **kwargs):
        # The runner also supplies a privileged Task kwarg. Deliberately ignore it.
        return InstructionAgent(tools=tools, domain_policy=domain_policy, llm=kwargs['llm'], llm_args=kwargs.get('llm_args'))
    registry.register_agent_factory(factory, name)
    return name

def anthropic_to_converse(messages):
    mapped = []
    for message in messages:
        blocks = []
        content = message.get('content', [])
        if isinstance(content, str):
            content = [{'type': 'text', 'text': content}]
        for block in content:
            kind = block.get('type')
            if kind == 'text':
                blocks.append({'text': block['text']})
            elif kind == 'tool_use':
                blocks.append({'toolUse': {'toolUseId': block['id'], 'name': block['name'], 'input': block.get('input', {})}})
            elif kind == 'tool_result':
                value = block.get('content', '')
                text = value if isinstance(value, str) else json.dumps(value)
                tool_result = {'toolUseId': block['tool_use_id'], 'content': [{'text': text}]}
                if block.get('is_error'):
                    tool_result['status'] = 'error'
                blocks.append({'toolResult': tool_result})
            elif kind == 'thinking':
                blocks.append({'reasoningContent': {'reasoningText': {'text': block.get('thinking', ''), 'signature': block['signature']}}})
            else:
                raise DecisionFailure(f'Unsupported candidate message block: {kind}')
        mapped.append({'role': message['role'], 'content': blocks})
    return mapped

def converse_to_anthropic(response, model_id):
    from .response_rules import OPENAI_MODEL_PREFIXES, QWEN_MODEL_PREFIXES
    blocks = []
    for block in response.get('output', {}).get('message', {}).get('content', []):
        if 'text' in block:
            blocks.append({'type': 'text', 'text': block['text']})
        elif 'toolUse' in block:
            tool = block['toolUse']
            blocks.append({'type': 'tool_use', 'id': tool['toolUseId'], 'name': tool['name'], 'input': tool.get('input', {})})
        elif 'reasoningContent' in block:
            if str(model_id).startswith(OPENAI_MODEL_PREFIXES + QWEN_MODEL_PREFIXES):
                continue
            reasoning = block['reasoningContent'].get('reasoningText')
            if reasoning:
                blocks.append({'type': 'thinking', 'thinking': reasoning.get('text', ''), 'signature': reasoning.get('signature', '')})
    raw = response.get('usage', {})
    return {'content': blocks, 'model': model_id, 'stop_reason': response.get('stopReason'),
            'usage': {'input_tokens': raw.get('inputTokens', 0), 'output_tokens': raw.get('outputTokens', 0),
                      'cache_read_input_tokens': raw.get('cacheReadInputTokens', 0),
                      'cache_creation_input_tokens': raw.get('cacheWriteInputTokens', 0)}}
