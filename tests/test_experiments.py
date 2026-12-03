import csv
import importlib
import json
from pathlib import Path

import pytest

from experiments.settings import ROOT, load_settings
from experiments.methods.prompt.profiles import native_profile
from experiments.methods.code import native_ace
from experiments.methods.code.artifacts import materialize_code
from harness_survey import METHODS


def test_final_settings_cover_each_run_once():
    with (ROOT.parent / "data/deployments.csv").open(newline="") as stream:
        runs = {r["deployment"]: r for r in csv.DictReader(stream) if r["kind"] == "run"}
    seen = []
    for method in METHODS:
        for group in json.loads((ROOT / "configs" / f"{method}.json").read_text()):
            for rid in group["runs"]:
                seen.append(rid)
                row = runs[rid]
                assert all(row[key] == group[key] for key in ("method", "benchmark", "stack"))
    assert sorted(seen) == sorted(runs)


@pytest.mark.parametrize("benchmark,search,working,selection", [
    ("appworld", 60, 12, 12), ("scienceworld", 120, 30, 30), ("tau2", 30, 12, 12)])
def test_panels_and_tuned_settings(benchmark, search, working, selection):
    run = load_settings(f"claude-{benchmark}-gepa-medium-101")
    panels = run["panels"]
    assert [len(panels[k]) for k in ("search", "working_search", "selection")] == [search, working, selection]
    assert set(panels["working_search"]) <= set(panels["search"])
    assert set(panels["search"]).isdisjoint(panels["selection"])
    assert run["hours"] == 24 and run["cap_usd"] == (160 if benchmark == "tau2" else 40)
    assert run["options"] == native_profile("GEPA", "E_MED", 101, search, selection)


def test_dspy_decision_adapters_load_and_parse_without_a_model():
    from experiments.methods.prompt.dspy import shared
    modules = sorted((ROOT / "methods/prompt/dspy").glob("*.py"))
    for p in modules:
        if p.stem == "shared":
            continue
        adapter = importlib.import_module(f"experiments.methods.prompt.dspy.{p.stem}")
        assert adapter.parse_completion('{"content":"look"}')["content"] == "look"
        assert adapter.ModelRefusal is shared.ModelRefusal


def test_native_ace_reference_playbook_and_appworld_code_package(tmp_path):
    assets = Path(native_ace.__file__).parent / "ace"
    start = native_ace.normalize_non_tau_empty_playbook("APPW", "(empty)", assets)
    assert all(line.startswith("## ") for line in start.splitlines() if line.strip())
    assert native_ace.normalize_non_tau_empty_playbook("APPW", "abc", assets) == "abc"
    reference = ROOT / "benchmarks/appworld/starts/shinkaevolve/harness.py"
    destination = tmp_path / "candidate"
    materialize_code("APPW", reference, destination)
    assert (destination / "harness.py").read_bytes() == reference.read_bytes()
    assert (destination / "agent/react_prompt.txt").is_file()


def test_internal_imports_and_fixed_assets(tmp_path):
    import ast
    import sys
    from importlib.util import resolve_name
    from experiments.methods.code.artifacts import materialize_playbook

    from experiments.methods.code.context import PROFILE_FILES

    external = set(("appworld dspy gepa jinja2 json_repair litellm numpy opro optuna pandas "
                    "prompt_optim_agent scienceworld shinka tasks tau2 torch").split())
    sources = list(ROOT.rglob("*.py"))
    modules = {".".join(p.relative_to(ROOT.parent).with_suffix("").parts) for p in sources}
    modules.add("harness_survey")
    packages = {name.rpartition(".")[0] for name in modules}
    playbook = ROOT / "benchmarks/appworld/starts/ace/playbook.txt"
    for benchmark in ("appworld", "scienceworld", "tau2"):
        materialize_playbook(benchmark, playbook, tmp_path / benchmark)

    for source in sources:
        package = ".".join(source.parent.relative_to(ROOT.parent).parts)
        assembled = tmp_path / source.stem if source.parent.name == "ace_executors" else None
        tree = ast.parse(source.read_text())
        search_paths = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "sys.path.insert" and len(node.args) == 2:
                arg = node.args[1]
                if isinstance(arg, ast.Call) and ast.unparse(arg.func) == "str" and len(arg.args) == 1:
                    search_paths.add(arg.args[0])
            if isinstance(node, ast.ImportFrom):
                base = resolve_name("." * node.level + (node.module or ""), package)
                if base in packages:
                    names = [f"{base}.{alias.name}" for alias in node.names]
                else:
                    names = [base]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                continue
            for name in names:
                if name.split(".")[0] in sys.stdlib_module_names | external:
                    continue
                if assembled and (assembled / (name.split(".")[-1] + ".py")).is_file():
                    continue
                assert name in modules or name in packages, f"{source}: missing {name}"

        # Follow literal file locations relative to this module or its deployed package.
        for node in ast.walk(tree):
            if node in search_paths:  # Python also searches installed packages when this directory is absent.
                continue
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div) and isinstance(node.right, ast.Constant):
                if ast.unparse(node.left) in {"Path(__file__).parent", "Path(__file__).resolve().parent", "HERE", "here"}:
                    assert ((assembled or source.parent) / node.right.value).exists()
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "with_name":
                if ast.unparse(node.func.value) == "Path(__file__)" and isinstance(node.args[0], ast.Constant):
                    assert source.with_name(node.args[0].value).is_file()

    code = ROOT / "methods/code"
    for name in (*PROFILE_FILES.values(), "ace/appworld.txt", "ace/scienceworld.txt"):
        assert (code / name).is_file()
