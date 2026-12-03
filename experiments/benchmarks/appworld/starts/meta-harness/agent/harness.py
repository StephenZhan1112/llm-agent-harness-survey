"""Seed AgentHarness: the official AppWorld ReAct agent (AppWorld 0.1.3.post1 experiments).

This is the single-model ReAct loop from the official ReCoMA pipeline
(experiments/code/recoma/{react_controller,appworld_prompted_lm,appworld_env_models}.py and
experiments/configs/react_gpt4o_test_normal.jsonnet). It matches, call for call, the reimplementation
used by the earlier AppWorld integration canary:

- prompt: Jinja2 rendering of the official ``react_prompt.txt`` (experiments/prompts/react.txt,
  sha256 d1cd7b7e...) with main_user, app_descriptions and input_str
- thread: "ASSISTANT:\\n" + action + "\\n\\n" and "USER:\\nOutput:\\n```\\n" + observation + "```\\n\\n"
- history trimming at 20000 characters; prompt truncation at 50000 characters
- role split on "(USER|ASSISTANT|SYSTEM):\\n"; stop "```\\n" plus a post-hoc stop cut and lstrip
- code: the first full ```python block, else a trailing partial block
- loop ends when the task is completed, on an "[EOQ]" reply, at 100 model calls or 500 executions

Adaptations for the Anthropic message API: consecutive same-role messages are concatenated, a
SYSTEM split would be sent as user text (the template has none), whitespace-only content becomes
"(empty)", and if a request would end with an assistant message (only after a reply without a
code block) NO_CODE_NOTE is appended.
"""

import copy
import json
import re
from pathlib import Path

import jinja2

PROMPT_PATH = Path(__file__).resolve().parent / "react_prompt.txt"
STOP = ["```\n"]
MAX_TOKENS = 16000
MAX_OUTPUT_LENGTH = 20000
MAX_PROMPT_LENGTH = 50000
MAX_LLM_CALLS = 100
MAX_ENV_CALLS = 500
EOQ = "[EOQ]"
NO_CODE_NOTE = ("No ```python code block was found in your previous message, so nothing was executed. "
                "Continue with the next step as a ```python code block.")
FULL_CODE_REGEX = r"```python\n(.*?)```"
PARTIAL_CODE_REGEX = r".*```python\n(.*)"


class Action:
    def __init__(self, action_str, extracted_code):
        self.action_str = action_str
        self.extracted_code = extracted_code


class Observation:
    def __init__(self, raw_observation):
        self.raw_observation = raw_observation


def build_message_thread(history):
    out = ""
    for message in history:
        if isinstance(message, Action):
            out += "ASSISTANT:\n" + message.action_str.replace("Task:", "Task :") + "\n\n"
        else:
            out += "USER:\n" + "Output:\n" + "```\n" + message.raw_observation + "```\n\n"
    return out


def build_action_input(instruction, history):
    """AppworldReactController.next_step_and_action_input (max_output_length trimming)."""
    output_str = instruction + "\n\n" + build_message_thread(history)
    new_history = copy.deepcopy(history)
    obs_idx = 0
    while len(output_str) > MAX_OUTPUT_LENGTH:
        output_str = instruction + "\n\n"
        found_block = False
        if obs_idx < len(new_history) - 5:
            for midx, message in enumerate(new_history[obs_idx:]):
                if isinstance(message, Observation):
                    message.raw_observation = "[NOT SHOWN FOR BREVITY]"
                    found_block = True
                    obs_idx += midx + 1
                    break
            if not found_block:
                obs_idx = len(new_history)
        if not found_block and len(new_history):
            output_str += "[TRIMMED HISTORY]\n\n"
            new_history = new_history[1:]
            found_block = True
        if not found_block:
            raise ValueError("No blocks found to be removed")
        output_str += build_message_thread(new_history)
    return output_str


def truncate_input(input_str):
    """AppworldPromptedLMModel.truncate_input (max_prompt_length=50000)."""
    goal_index = input_str.rfind("Task:")
    if goal_index == -1:
        raise ValueError("No goal found in input string")
    next_new_line_index = input_str.find("\n", goal_index) + 1
    init_prompt, prompt = input_str[:next_new_line_index], input_str[next_new_line_index:]
    if len(init_prompt) > MAX_PROMPT_LENGTH:
        raise ValueError("Input prompt longer than max allowed length")
    if len(prompt) > MAX_PROMPT_LENGTH - len(init_prompt):
        new_prompt = prompt[-(MAX_PROMPT_LENGTH - len(init_prompt)):]
        cmd_index = new_prompt.find("ASSISTANT:") if "ASSISTANT:" in new_prompt else 0
        prompt = "\n[TRIMMED HISTORY]\n\n" + new_prompt[cmd_index:]
    return init_prompt + prompt


def extract_role_messages(input_str):
    """recoma LMGenerator.extract_role_messages (role-marker branch)."""
    messages, last_start = [], 0
    for m in re.finditer("(USER|ASSISTANT|SYSTEM):\n", input_str, flags=re.IGNORECASE):
        last_end = m.span()[0]
        if not messages:
            if last_end != 0:
                raise ValueError("Start of the prompt has no assigned role")
        else:
            messages[-1]["content"] = input_str[last_start:last_end]
        messages.append({"role": m.group(1).lower(), "content": None})
        last_start = m.span()[1]
    messages[-1]["content"] = input_str[last_start:]
    return messages


def to_api_messages(role_messages):
    out = []
    for m in role_messages:
        role = "user" if m["role"] == "system" else m["role"]
        if out and out[-1]["role"] == role:
            out[-1]["content"] += m["content"]
        else:
            out.append({"role": role, "content": m["content"]})
    for m in out:
        if not m["content"].strip():
            m["content"] = "(empty)"
    if out[-1]["role"] == "assistant":
        out.append({"role": "user", "content": NO_CODE_NOTE})
    return out


def extract_code(action_output):
    """AppworldReactController.extract_code_format_output with ignore_multiple_calls=True."""
    for m in re.finditer(FULL_CODE_REGEX, action_output, flags=re.DOTALL):
        return m.group(1).strip(), action_output[: m.end()]
    output_code, out = "", action_output
    partial = re.match(PARTIAL_CODE_REGEX, action_output, flags=re.DOTALL)
    if partial:
        output_code += partial.group(1).strip()
        if not out.endswith("\n"):
            out += "\n"
        out += "```"
    return (output_code or None), out


class AgentHarness:
    def __init__(self):
        self.template = jinja2.Template(PROMPT_PATH.read_text())

    def render(self, main_user, app_descriptions, input_str):
        return self.template.render(main_user=main_user, app_descriptions=app_descriptions,
                                    input_str=input_str)

    def run(self, env):
        task = env.task
        instruction, supervisor = task["instruction"], task["supervisor"]
        app_descriptions = json.dumps(
            [{"name": k, "description": v} for (k, v) in task["app_descriptions"].items()], indent=1)
        history = []
        llm_calls = env_calls = 0
        while llm_calls < MAX_LLM_CALLS and env_calls < MAX_ENV_CALLS:
            lm_input = truncate_input(self.render(supervisor, app_descriptions,
                                                  build_action_input(instruction, history)))
            messages = to_api_messages(extract_role_messages(lm_input))
            result = env.llm(messages, stop_sequences=STOP, max_tokens=MAX_TOKENS)
            llm_calls += 1
            text = result.text
            for stop in STOP:
                if stop in text:
                    text = text[: text.index(stop)]
            text = text.lstrip()
            if text.startswith(EOQ):
                return
            code, action_str = extract_code(text)
            history.append(Action(action_str, code))
            if code is None:
                continue
            observation = env.execute(code)
            env_calls += 1
            history.append(Observation(observation.output))
            if observation.task_completed:
                return
