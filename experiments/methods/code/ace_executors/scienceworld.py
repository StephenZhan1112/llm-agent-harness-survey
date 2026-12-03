"""Accepted ACE ScienceWorld action protocol, frozen generator deployment."""
from pathlib import Path
from ace_state import ACEState, render


def run_episode(env, llm):
    here = Path(__file__).parent
    observation = env.reset()
    values = {"playbook": (here / "playbook.txt").read_text(), "input_str": env.task_description(),
        "initial_observation": observation, "action_templates": "\n".join("- " + t for t in env.action_templates()),
        "max_steps": "100"}
    state = ACEState(render((here / "generator.txt").read_text(), values), "action")
    for _ in range(100):
        text = llm.complete(state.trimmed_messages)
        code, fixed = state.extract_code_and_fix_content(text)
        state.messages.append({"role": "assistant", "content": fixed + "\n\n"})
        action = next((line.strip() for line in code.splitlines() if line.strip()), "")
        if not action:
            observation = "No action found. Write exactly one action inside an action fenced block."
        elif action.lower() == "check valid actions":
            observation = "Valid actions:\n" + "\n".join(env.valid_actions())
        else:
            observation, done = env.step(action)
            if done:
                return
        state.messages.append({"role": "user", "content": "Output:\n```\n" +
            state.truncate_output(observation) + "```\n\n"})
