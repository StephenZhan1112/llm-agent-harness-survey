"""Accepted ACE tau2 generator: official policy/loop plus advisory playbook."""
from pathlib import Path
from reference_policy import ReferencePolicy

def create_policy(context):
    policy = ReferencePolicy(context)
    here = Path(__file__).parent
    policy.system += "\n" + (here / "playbook_section.txt").read_text().format(playbook=(here / "playbook.txt").read_text())
    return policy
