import re
import shutil

import pytest

import harness_survey as hs


def test_committed_outputs_are_current():
    assert hs.main(["--check"]) == 0


def test_build_is_deterministic():
    assert hs.build() == hs.build()


def test_study_design_and_outcomes_are_complete():
    survey = hs.load()
    runs = survey.runs
    assert len(runs) == 344 and len(survey.deployments) == 469
    assert sum(d["episodes"] for d in survey.deployments) == 50_448
    assert sum(r["stack"] == "claude" for r in runs) == 264
    assert {r["stack"] for r in runs if r["benchmark"] == "tau2" and r["budget"] == "medium"} == set(hs.STACKS)
    # Failed and refused episodes stay in the data and count as zero.
    assert sum(d["deployment_failures"] for d in survey.deployments) == 9
    refused = [d for d in survey.deployments if d["provider_refusals"]]
    assert sum(d["provider_refusals"] for d in refused) == 50
    assert {(d["stack"], d["benchmark"]) for d in refused} == {("claude", "appworld")}
    assert all(abs(r["gain"] - (r["score"] - r["start_score"])) < 1e-12 for r in runs)


def github_anchors(page):
    return {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-")
            for h in re.findall(r"^#+ (.+)$", page, flags=re.MULTILINE)}


def test_readme_links_resolve():
    outputs = hs.build()
    pages = {path: body.decode("utf-8") for path, body in outputs.items() if path.endswith(".md")}
    readme = pages["README.md"]
    links = re.findall(r"\]\(([^)#\s]*)(?:#([^)\s]+))?\)", readme)
    for path, anchor in links:
        if path.startswith("https://"):
            continue
        assert not path or path in outputs or (hs.ROOT / path).exists(), path
        assert not anchor or anchor in github_anchors(pages[path or "README.md"]), (path, anchor)


def test_literature_map_and_decision_rules():
    s = hs.load()
    assert len(s.methods) == 18 and len(s.literature) == 35
    ids = {r["id"]: r["decisions"].split(";") for r in s.literature}
    assert "protegi" not in ids and any(m["id"] == "protegi" for m in s.methods)
    assert [sum(topic in tags for tags in ids.values()) for topic in hs.TOPICS] == [14, 8, 11, 11, 13, 3]
    assert ids["instinct"] == ["generation"]
    assert ids["evotune"] == ["state_update"]
    assert ids["funbo"] == ["recommendation"]


def test_readme_pairs_each_figure_with_a_dark_version_and_alt_text():
    import xml.etree.ElementTree as ET
    readme = (hs.ROOT / "README.md").read_text()
    pictures = re.findall(r"<picture>.*?</picture>", readme, flags=re.S)
    assert len(pictures) == 4 and "search-decisions" in pictures[0]
    for picture in pictures:
        light = re.search(r'<img src="([^"]+)-light.svg"', picture)[1]
        dark = re.search(r'<source media="\(prefers-color-scheme: dark\)" srcset="([^"]+)-dark.svg"', picture)[1]
        assert light == dark and re.search(r'alt="[^"]+"', picture)
        for mode in ("light", "dark"):
            root = ET.parse(hs.ROOT / f"{light}-{mode}.svg").getroot()
            assert root.tag.endswith("}svg") and root.get("viewBox")


def broken(tmp_path, file, pattern, replacement):
    shutil.copytree(hs.ROOT / "data", tmp_path / "data")
    shutil.copy(hs.ROOT / "README.md", tmp_path / "README.md")
    path = tmp_path / file
    text = path.read_text(encoding="utf-8")
    changed = re.sub(pattern, replacement, text, count=1, flags=re.MULTILINE)
    assert changed != text, "the mutation did not apply"
    path.write_text(changed, encoding="utf-8")
    return tmp_path


RUN = "claude-appworld-gepa-low-101"
CASES = {  # name: (file, pattern, replacement, expected location, expected problem)
    "score above 1": ("data/episodes.csv", r",scored,1\.0$", ",scored,1.4", "data/episodes.csv:", "not in [0, 1]"),
    "failure with a score": ("data/episodes.csv", r"^(.*,deployment_failure),.*$", r"\1,0.5",
                             "data/episodes.csv:", "deployment_failure episode scores 0"),
    "unknown status": ("data/episodes.csv", r",scored,", ",passed,", "data/episodes.csv:", "unknown status"),
    "non-binary AppWorld score": ("data/episodes.csv", r"^(claude-appworld-[^\n]*,scored),1\.0$", r"\1,0.5",
                                  "data/episodes.csv:", "appworld scores are binary"),
    "short row": ("data/episodes.csv", r"^(claude-appworld-[^\n]*),scored,1\.0$", r"\1,scored",
                  "data/episodes.csv:", "expected 6 fields"),
    "renamed column": ("data/episodes.csv", r"^(.*),score$", r"\1,points", "data/episodes.csv:1", "columns"),
    "missing episode": ("data/episodes.csv", rf"^{RUN},.*\n", "", "data/deployments.csv:",
                        f"{RUN}: 119 episodes, expected 120"),
    "unpaired trial seed": ("data/episodes.csv", rf"^({RUN},[^,]+,\d+,)\d+", r"\g<1>7", "data/deployments.csv:",
                            "trial seeds differ from its paired start"),
    "seed outside the design": ("data/deployments.csv", rf"^{RUN},run,(.*),low,101,", rf"{RUN},run,\1,low,404,",
                                "data/deployments.csv:", "seed 404 not used at low budget"),
    "missing start deployment": ("data/deployments.csv", r"^claude-appworld-start-common-b1,.*\n", "",
                                 "data/deployments.csv", "missing ['claude-appworld-start-common-b1']"),
    "study method dropped": ("data/methods.csv", r"^(gepa,.*),gepa$", r"\1,", "data/methods.csv",
                             "study_method values"),
    "unknown decision": ("data/literature.csv", r"generation;", "generator;", "data/literature.csv:", "decisions"),
    "insecure link": ("data/literature.csv", r"https://arxiv\.org", "http://arxiv.org", "data/literature.csv:",
                      "url must start with https://"),
    "missing README block": ("README.md", r"^<!-- END methods -->", "", "README.md", "generated blocks"),
}


@pytest.mark.parametrize("case", CASES)
def test_invalid_data_is_rejected_with_its_location(tmp_path, case):
    file, pattern, replacement, location, problem = CASES[case]
    with pytest.raises(hs.DataError) as error:
        hs.build(broken(tmp_path, file, pattern, replacement))
    assert str(error.value).startswith(location)
    assert problem in str(error.value)
