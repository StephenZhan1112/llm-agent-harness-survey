# EVOLVE-BLOCK-START
"""Official agent loop expressed through the accepted native policy sandbox."""


class ReferencePolicy:
    def __init__(self, context):
        self.system = context['official_system_prompt']
        self.tools = context['tools']
        self.messages = []
        for message in context['history']:
            self._append(message['role'], [{'type': 'text', 'text': message['content']}])

    def _append(self, role, blocks):
        if self.messages and self.messages[-1]['role'] == role:
            self.messages[-1]['content'].extend(blocks)
        else:
            self.messages.append({'role': role, 'content': list(blocks)})

    def act(self, observation, rt):
        incoming = observation['incoming']
        if incoming['kind'] == 'user_message':
            self._append('user', [{'type': 'text', 'text': incoming['content']}])
        else:
            self._append('user', [
                {'type': 'tool_result', 'tool_use_id': r['tool_call_id'], 'content': r['content']}
                for r in incoming['results']])
        result = rt.llm(self.messages, system=self.system, tools=self.tools)
        self._append('assistant', result['content'])
        return {'content': result['text'] or None, 'tool_calls': result['tool_calls'] or None}


def create_policy(context):
    return ReferencePolicy(context)

# EVOLVE-BLOCK-END
