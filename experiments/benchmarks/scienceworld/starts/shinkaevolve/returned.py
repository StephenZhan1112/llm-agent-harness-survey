# EVOLVE-BLOCK-START
"""Reference whole-episode program, executed only inside the accepted sandbox."""


def run_episode(env, llm):
    observation = env.reset()
    # Byte-equivalent base instruction and observable message construction to
    # episode.py + reference_harness.json, expressed as an evolvable program.
    system = '''You control an agent in ScienceWorld. Complete the given scientific task using the
environment's textual actions. Return exactly one action per turn as Action: <command>.
Use observations and the action templates to plan. Commands such as look around and inventory
are available. You may explore, take objects, move, inspect and interact with the environment.
Do not invent observations. No evaluator score or hidden solution is available.'''
    system += '\n\nRead the task carefully. Identify the relevant objects and locations, inspect them, and perform the required scientific procedure. Keep track of what you have already tried and use the observations to correct your plan. Return one Action: command each turn.'
    task = 'Task: ' + env.task_description() + '\nAction templates:\n' + '\n'.join(env.action_templates())
    messages = [{'role': 'user', 'content': task + '\nInitial observation:\n' + observation}]
    for _ in range(100):
        text = llm.complete(messages, system=system)
        action = ''
        for line in text.strip().splitlines():
            line = line.strip().strip('`').strip()
            if line.startswith('>'):
                line = line[1:].strip().strip('`').strip()
            if line.lower().startswith('action:'):
                line = line[7:].strip().strip('`').strip()
            if line:
                action = line[:300]
                break
        observation, done = env.step(action)
        replay = text if text.strip() else 'Action: ' + action
        messages.extend([{'role': 'assistant', 'content': replay}, {'role': 'user', 'content': observation}])
        if done:
            return

# EVOLVE-BLOCK-END
