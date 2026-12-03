"""Materialize immutable benchmark-native packages from method artifacts."""
from pathlib import Path
import shutil


HERE = Path(__file__).resolve().parent


def materialize_code(benchmark, artifact_path, destination, reference_package=None):
    """Attach fixed reference helpers without exposing vendor code to proposals.

    The optimized file still owns the entire solve/task/tool interaction. These
    helpers merely make the official initial reference harness deployable.
    """
    source = Path(artifact_path)
    if benchmark not in ("APPW", "appworld") or not source.is_file():
        raise ValueError("This materializer is for AppWorld single-file candidates")
    package = Path(reference_package or HERE.parents[1] / "benchmarks/appworld/starts/shinkaevolve")
    destination = Path(destination)
    shutil.copytree(package, destination, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copyfile(source, destination / "harness.py")
    return {"kind": "package", "path": str(destination), "entry": "harness"}


def materialize_playbook(benchmark, playbook, destination, assets=None):
    """Return benchmark harness descriptor, retaining accepted ACE generators."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    assets = Path(assets or HERE / "ace_assets")
    shutil.copyfile(playbook, destination / "playbook.txt")
    if benchmark in ("APPW", "appworld"):
        shutil.copyfile(HERE / "ace_executors/appworld.py", destination / "harness.py")
        shutil.copyfile(assets / "ace_state.py", destination / "ace_state.py")
        shutil.copyfile(assets / "appworld_generator.txt", destination / "generator.txt")
        return {"kind": "package", "path": str(destination), "entry": "harness"}
    if benchmark in ("TAU2T", "tau2"):
        shutil.copyfile(HERE / "ace_executors/tau2.py", destination / "policy.py")
        shutil.copyfile(assets / "tau2_reference_policy.py", destination / "reference_policy.py")
        shutil.copyfile(assets / "tau2_playbook_section.txt", destination / "playbook_section.txt")
        return {"kind": "code", "program_dir": str(destination), "entry": "policy.py"}
    if benchmark in ("SCIW", "scienceworld"):
        shutil.copyfile(HERE / "ace_executors/scienceworld.py", destination / "candidate.py")
        shutil.copyfile(assets / "ace_state.py", destination / "ace_state.py")
        shutil.copyfile(assets / "scienceworld_generator.txt", destination / "generator.txt")
        return {"kind": "program", "program_dir": str(destination), "entry": "candidate.py", "function": "run_episode"}
    raise ValueError(benchmark)
