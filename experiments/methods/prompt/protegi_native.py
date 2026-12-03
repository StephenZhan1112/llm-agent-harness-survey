"""Load the ProTeGi optimizer and UCB evaluator from the upstream src directory."""
import importlib
import sys
from pathlib import Path


def load(source):
    from types import SimpleNamespace

    source = Path(source).resolve()
    sys.path.insert(0, str(source))
    modules = {}
    for name in ("config", "evaluators", "optimizers", "scorers", "utils"):
        module = importlib.import_module(name)
        location = getattr(module, "__file__", None)
        if not location or Path(location).resolve().parent != source:
            raise RuntimeError("Unexpected native module: " + name)
        modules[name] = module
    return SimpleNamespace(optimizers=modules["optimizers"], evaluators=modules["evaluators"])
