import hashlib
import sys
import types
from pathlib import Path

def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def load_native(source):
    PA_SRC = Path(source) / "src"
    if str(PA_SRC) not in sys.path:
        sys.path.insert(0, str(PA_SRC))
    pkg = types.ModuleType("prompt_optim_agent")
    pkg.__path__ = [str(PA_SRC / "prompt_optim_agent")]
    pkg.__file__ = str(PA_SRC / "prompt_optim_agent" / "__init__.py") + " (not executed: re-export stub)"
    sys.modules["prompt_optim_agent"] = pkg
    lm = types.ModuleType("prompt_optim_agent.language_model")
    lm.LANGUAGE_MODELS = {}

    def get_language_model(language_model_name):  # same contract as the native registry function
        assert language_model_name in lm.LANGUAGE_MODELS.keys(), \
            f"Language model type {language_model_name} is not supported."
        return lm.LANGUAGE_MODELS[language_model_name]

    lm.get_language_model = get_language_model
    sys.modules["prompt_optim_agent.language_model"] = lm
    pkg.language_model = lm
    import prompt_optim_agent.search_algo as search_algo_pkg
    import prompt_optim_agent.search_algo.mcts as mcts_mod
    import prompt_optim_agent.world_model as world_model_pkg
    import prompt_optim_agent.world_model.world_model as world_model_mod
    import prompt_optim_agent.agent as agent_mod
    import tasks as tasks_pkg
    import tasks.base_task as base_task_mod
    _NATIVE = types.SimpleNamespace(lm=lm, search_algo_pkg=search_algo_pkg, mcts=mcts_mod,
                                    world_model_pkg=world_model_pkg, world_model=world_model_mod,
                                    agent=agent_mod, tasks_pkg=tasks_pkg, base_task=base_task_mod)
    return _NATIVE

def tree_snapshot(nodes):
    return [{"id": n.id, "parent": None if n.parent is None else n.parent.id, "depth": n.depth,
             "reward": float(n.reward), "q": float(n.Q), "n_backups": len(n.cum_rewards),
             "cum_rewards": [float(c) for c in n.cum_rewards], "visited": n.visited,
             "expand_times": n.expand_times, "is_terminal": bool(n.is_terminal),
             "children": [c.id for c in n.children], "prompt_sha256": sha(n.prompt), "prompt_chars": len(n.prompt)}
            for n in nodes]
