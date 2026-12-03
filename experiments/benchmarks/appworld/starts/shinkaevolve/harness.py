# EVOLVE-BLOCK-START
"""Sandbox-only ABI for the source-pinned official ReAct code seed."""
import importlib
from pathlib import Path
import sys
import time
from types import SimpleNamespace


class HarnessEnv:
    def __init__(self, task, rt):
        self.task, self.rt = task, rt
        self.limits = dict(rt.limits)
        self.limits.update(max_env_executions=rt.limits["max_env_calls"],
                           wall_clock_s=rt.limits["episode_wall_seconds"], candidate_idle_s=900)
        self.started = time.monotonic()
        self.ended = None

    def llm(self, messages, system=None, stop_sequences=None, max_tokens=None):
        if self.ended:
            raise self.rt.EpisodeOver(self.ended)
        return SimpleNamespace(**self.rt.llm(messages, system=system,
                                             stop_sequences=stop_sequences, max_tokens=max_tokens))

    def execute(self, code):
        if self.ended:
            raise self.rt.EpisodeOver(self.ended)
        result = self.rt.execute(code)
        if result["task_completed"]:
            self.ended = "task_completed"
        return SimpleNamespace(**result)

    def log(self, **fields):
        if not self.ended:
            self.rt.log(**fields)

    def elapsed_s(self):
        return time.monotonic() - self.started


def solve(task, rt):
    sys.path.insert(0, str(Path(__file__).parent / "vendor"))
    module = importlib.import_module(__package__ + ".agent.harness")
    # The retained seed predates the formal common 4096-token executor ceiling.
    # None binds to that fixed host configuration, not its historical16000 cap.
    module.MAX_TOKENS = None
    return module.AgentHarness().run(HarnessEnv(task, rt))

# EVOLVE-BLOCK-END
