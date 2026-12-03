"""Load the scientific settings and task panels for a study run."""
import csv
import json
from pathlib import Path

from harness_survey import CAP

ROOT = Path(__file__).resolve().parent


def load_settings(deployment):
    with (ROOT.parent / "data/deployments.csv").open(newline="") as stream:
        row = next((r for r in csv.DictReader(stream)
                    if r["deployment"] == deployment and r["kind"] == "run"), None)
    if row is None:
        raise KeyError(deployment)
    configs = json.loads((ROOT / "configs" / f"{row['method']}.json").read_text())
    config, = (c for c in configs if deployment in c["runs"])
    panel = ROOT / "configs/panels" / f"{row['benchmark']}.json"
    seed = int(row["seed"])
    return {**{k: v for k, v in config.items() if k != "runs"},
            "seed": seed, "cap_usd": CAP[row["benchmark"], row["budget"]], "hours": 24,
            "panels": json.loads(panel.read_text()),
            "options": {k: seed if v == "{seed}" else v for k, v in config["options"].items()}}
