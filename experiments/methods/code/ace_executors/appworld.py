"""ACE's native generator conversation and parser, on the AppWorld sandbox ABI."""
import json
from pathlib import Path
from .ace_state import ACEState, render


def solve(task, rt):
    here = Path(__file__).parent
    playbook = (here / "playbook.txt").read_text()
    values = {"playbook": playbook, "input_str": task["instruction"],
              "app_descriptions": json.dumps([{"name": key, "description": value}
                  for key, value in task["app_descriptions"].items()], indent=1)}
    for key, value in task.get("supervisor", {}).items():
        values["main_user." + key] = str(value)
    state = ACEState(render((here / "generator.txt").read_text(), values), "python")
    for _ in range(int(rt.limits.get("max_llm_calls", 100))):
        reply = rt.llm(state.trimmed_messages)
        code, fixed = state.extract_code_and_fix_content(reply["text"])
        state.messages.append({"role": "assistant", "content": fixed + "\n\n"})
        result = rt.execute(code)
        if result.get("task_completed"):
            return
        state.messages.append({"role": "user", "content": "Output:\n```\n" +
            state.truncate_output(result.get("output", "")) + "```\n\n"})
