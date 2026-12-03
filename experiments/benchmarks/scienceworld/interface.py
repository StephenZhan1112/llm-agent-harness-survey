class DecisionFormatError(ValueError):
    """The executor's decision violates its declared structured-output contract."""

def messages_for(context):
    user = 'Task: ' + context['task_description'] + '\nAction templates:\n' + '\n'.join(context['action_templates'])
    messages = [{'role': 'user', 'content': user + '\nInitial observation:\n' + context['initial_observation']}]
    for item in context['history']:
        content = item.get('content')
        # The model interface rejects all-whitespace blocks. An empty native action remains
        # an empty action; represent that action canonically in replay only.
        if not isinstance(content, str) or not content.strip():
            content = 'Action: ' + item['action']
        messages.append({'role': 'assistant', 'content': content})
        messages.append({'role': 'user', 'content': item['observation']})
    return messages

def parse_action(response):
    if isinstance(response.get('action'), str):
        return response['action'].strip()
    text = response.get('content', '')
    # Parse the action using the reference agent’s rule.
    # Invalid and empty commands still go to the native environment, whose
    # observation lets the policy correct its next action within normal caps.
    for line in text.strip().splitlines():
        line = line.strip().strip('`').strip()
        if line.startswith('>'):
            line = line[1:].strip().strip('`').strip()
        if line.lower().startswith('action:'):
            line = line[len('action:'):].strip().strip('`').strip()
        if line:
            return line[:300]
    return ''

def optimization_projection(result):
    """Only S may return action trajectories to a method's proposal component."""
    keys = ('episode_id', 'phase', 'task_type_name', 'variation_id', 'status', 'native_score',
            'score_scaled', 'completed', 'termination', 'steps', 'model_calls', 'usage',
            'wall_seconds', 'cpu_seconds', 'harness_sha256', 'manifest_sha256')
    projected = {key: result.get(key) for key in keys}
    if result['phase'] == 'S':
        projected['trajectory'] = result.get('trajectory', [])
        projected['task_description'] = result.get('task_description')
        projected['initial_observation'] = result.get('initial_observation')
    return projected
