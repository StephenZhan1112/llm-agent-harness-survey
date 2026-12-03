"""Validate the survey data and regenerate every derived file.

    uv run python -m harness_survey           # rewrite derived files that are out of date
    uv run python -m harness_survey --check   # list stale derived files; exit 1 if any

In Python, build(root) returns every derived file as {relative path: bytes}
without writing anything, and load(root) returns the validated tables.
Both raise DataError("file:line: problem") on the first invalid input.
"""
from __future__ import annotations

import csv
import io
import math
import re
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent

DECISIONS = [  # (key, name, definition, question), in the order of the survey
    ("generation", "Generation condition selection",
     "chooses parents, context and the generator for the next proposal.",
     "Which parents, context and generator produce the next proposal?"),
    ("admission", "Candidate admission",
     "chooses which candidates receive initial or further evaluation.",
     "Which candidates receive initial or further evaluation?"),
    ("allocation", "Evaluation allocation",
     "chooses the number of tasks or repetitions, or the evaluation fidelity, for each admitted candidate.",
     "How much evaluation (tasks, repetitions or fidelity) does each admitted candidate receive?"),
    ("state_update", "Search state update", "chooses what to retain, discard or update.",
     "What is retained, discarded or updated for later decisions?"),
    ("recommendation", "Final recommendation",
     "chooses the candidate or candidate set delivered at termination.",
     "Which candidate or candidate set is delivered at termination?"),
]
TOPICS = [key for key, *_ in DECISIONS] + ["interactions"]
STACKS = {"claude": "Claude", "gpt": "GPT-5.6", "qwen": "Qwen3"}
BENCHMARKS = {"appworld": "AppWorld", "scienceworld": "ScienceWorld", "tau2": "τ²-bench"}
PANEL = {"appworld": 120, "scienceworld": 120, "tau2": 96}  # test episodes per deployment
CAPS = {"appworld": (20, 40, 80), "scienceworld": (20, 40, 80), "tau2": (80, 160, 320)}  # USD
BUDGETS = {"low": (101, 202, 303), "medium": (101, 202, 303, 404, 505), "high": (101, 202, 303)}
METHODS = {  # study method id: (display name, start group)
    "gepa": ("GEPA", "common"), "opro": ("OPRO", "common"), "protegi": ("ProTeGi", "common"),
    "promptagent": ("PromptAgent", "common"), "miprov2": ("MIPROv2", "miprov2"),
    "ace": ("ACE", "ace"), "shinkaevolve": ("ShinkaEvolve", "shinkaevolve"),
    "meta-harness": ("Meta-Harness", "meta-harness"),
}
STARTS = {"common": "Common start", "miprov2": "MIPROv2 start", "ace": "ACE start",
          "shinkaevolve": "ShinkaEvolve start", "meta-harness": "Meta-Harness start"}
DESIGN = {  # (stack, benchmark): budgets run
    ("claude", "appworld"): ("low", "medium", "high"),
    ("claude", "scienceworld"): ("low", "medium", "high"),
    ("claude", "tau2"): ("low", "medium", "high"),
    ("gpt", "tau2"): ("medium",),
    ("qwen", "tau2"): ("medium",),
}
BLOCKS = (1, 2, 3, 4, 5)  # block k holds optimizer seed 101*k and one deployment of each start
STATUSES = ("scored", "deployment_failure", "provider_refusal")

SCHEMA = {  # file: [(column, description)], the single source for validation and data/README.md
    "literature.csv": [
        ("id", "Short identifier."),
        ("name", "Short name used in tables and figures."),
        ("title", "Title of the work."),
        ("year", "Publication year."),
        ("venue", "Publication venue."),
        ("url", "Public link to the work."),
        ("decisions", "Semicolon-separated decisions under which the survey's text discusses the work: "
                      "generation, admission, allocation, state_update, recommendation, interactions."),
        ("evidence", "Evidence reported in the survey for a cataloged method, when available."),
    ],
    "methods.csv": [
        ("id", "Identifier of the work that introduced the method."),
        ("generation", "Rule for generation condition selection."),
        ("admission", "Rule for candidate admission."),
        ("allocation", "Rule for evaluation allocation."),
        ("state_update", "Rule for search state update."),
        ("recommendation", "Rule for final recommendation."),
        ("study_method", "Method id in the empirical study; empty if the method was not run."),
    ],
    "deployments.csv": [
        ("deployment", "Identifier of one harness deployed on the test panel."),
        ("kind", "run: the harness recommended by an optimizer run; start: a starting harness used as the paired control."),
        ("stack", "Model stack: claude, gpt or qwen."),
        ("benchmark", "appworld, scienceworld or tau2."),
        ("method", "Optimizer (runs only)."),
        ("budget", "Budget cap level: low, medium or high (runs only)."),
        ("seed", "Optimizer seed (runs only)."),
        ("start", "Start group: common (the starting instruction shared by GEPA, OPRO, ProTeGi and "
                  "PromptAgent) or the native start of miprov2, ace, shinkaevolve or meta-harness. For a run, "
                  "the start it was optimized from; for a start row, the harness deployed."),
        ("block", "Deployment block 1-5. A run is paired with the start deployment of its group in the same block."),
    ],
    "episodes.csv": [
        ("deployment", "Deployment identifier (deployments.csv)."),
        ("task", "Test task identifier of the benchmark."),
        ("repetition", "Repetition index of the task (0-3 on tau2, 0 elsewhere)."),
        ("trial_seed", "Seed of the episode; paired episodes share it."),
        ("status", "scored; deployment_failure (the deployed harness ended the episode without a benchmark "
                   "score); or provider_refusal (the model provider refused a request in the episode)."),
        ("score", "Native benchmark score mapped to [0, 1]: binary success on AppWorld and tau2, the "
                  "ScienceWorld score divided by 100 and floored at 0. Failed and refused episodes score 0."),
    ],
}


class DataError(ValueError):
    """An input file breaks the data contract; the message names file and line."""


@dataclass(frozen=True)
class Survey:
    methods: list[dict]
    literature: list[dict]
    deployments: list[dict]  # one row per deployment, with episodes, score, failures, refusals
    runs: list[dict]  # the kind == "run" rows, with start_score and gain added


def _read(root: Path, name: str) -> list[dict]:
    path = root / "data" / name
    if not path.is_file():
        raise DataError(f"data/{name}: file missing")
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        expected = [col for col, _ in SCHEMA[name]]
        if reader.fieldnames != expected:
            raise DataError(f"data/{name}:1: columns {reader.fieldnames}, expected {expected}")
        rows = list(reader)
    for line, row in enumerate(rows, start=2):
        row["_where"] = f"data/{name}:{line}"
        _check(None not in row and None not in row.values(), row, f"expected {len(expected)} fields")
    return rows


def _check(ok: bool, row: dict, problem: str) -> None:
    if not ok:
        raise DataError(f"{row['_where']}: {problem}")


def _int(row: dict, col: str) -> int:
    _check(re.fullmatch(r"\d+", row[col]) is not None, row, f"{col} {row[col]!r} is not an integer")
    return int(row[col])


def _deployment_id(d: dict) -> str:
    if d["kind"] == "run":
        return f"{d['stack']}-{d['benchmark']}-{d['method']}-{d['budget']}-{d['seed']}"
    return f"{d['stack']}-{d['benchmark']}-start-{d['start']}-b{d['block']}"


def load(root: Path | str = ROOT) -> Survey:
    """Read data/*.csv, enforce the study design and pairing, and derive scores."""
    root = Path(root)
    literature, methods = _read(root, "literature.csv"), _read(root, "methods.csv")
    works = {}
    for r in literature:
        _check(re.fullmatch(r"[a-z0-9][a-z0-9-]*", r["id"]) is not None, r, f"bad id {r['id']!r}")
        _check(r["id"] not in works, r, f"duplicate id {r['id']!r}")
        _check(r["url"].startswith("https://"), r, "url must start with https://")
        _check(re.fullmatch(r"(19|20)\d\d", r["year"]) is not None, r, f"bad year {r['year']!r}")
        _check(all(r[c].strip() for c in ("name", "title", "venue")), r, "empty name, title or venue")
        topics = r["decisions"].split(";")
        _check(all(t in TOPICS for t in topics) and len(set(topics)) == len(topics),
               r, f"decisions {r['decisions']!r} must be distinct values from {TOPICS}")
        works[r["id"]] = r
    # ProTeGi appears in the method catalog and study.
    works["protegi"] = {'name': 'ProTeGi', 'year': '2023', 'venue': 'EMNLP', 'url': 'https://aclanthology.org/2023.emnlp-main.494/'}
    seen = set()
    for r in methods:
        _check(r["id"] in works and r["id"] not in seen, r, f"id {r['id']!r} is not a distinct cataloged work")
        _check(all(r[key].strip() for key, *_ in DECISIONS), r, "every decision needs a rule")
        _check(r["study_method"] in ("", *METHODS), r, f"unknown study_method {r['study_method']!r}")
        seen.add(r["id"])
        r.update({c: works[r["id"]][c] for c in ("name", "year", "venue", "url")})
        r["evidence"] = works[r["id"]].get("evidence", "")
    study = sorted(r["study_method"] for r in methods if r["study_method"])
    if study != sorted(METHODS):
        raise DataError(f"data/methods.csv: study_method values {study}, expected {sorted(METHODS)}")

    deployments = _read(root, "deployments.csv")
    by_id, runs = {}, []
    for d in deployments:
        _check((d["stack"], d["benchmark"]) in DESIGN, d, f"no study of {d['stack']} on {d['benchmark']}")
        _check(d["kind"] in ("run", "start"), d, f"kind {d['kind']!r} is not run or start")
        d["block"] = _int(d, "block")
        _check(d["block"] in BLOCKS, d, f"block {d['block']} not in {BLOCKS}")
        if d["kind"] == "run":
            _check(d["method"] in METHODS, d, f"unknown method {d['method']!r}")
            _check(d["budget"] in DESIGN[d["stack"], d["benchmark"]], d, f"budget {d['budget']!r} not run")
            d["seed"] = _int(d, "seed")
            _check(d["seed"] in BUDGETS[d["budget"]], d, f"seed {d['seed']} not used at {d['budget']} budget")
            _check(d["block"] == d["seed"] // 101, d, "a run's block must match its seed")
            _check(d["start"] == METHODS[d["method"]][1], d, f"{d['method']} starts from its own group")
            runs.append(d)
        else:
            _check(d["start"] in STARTS and not (d["method"] or d["budget"] or d["seed"]),
                   d, "a start row has a known start group and no method, budget or seed")
        _check(d["deployment"] == _deployment_id(d), d, f"deployment id should be {_deployment_id(d)!r}")
        _check(d["deployment"] not in by_id, d, f"duplicate deployment {d['deployment']!r}")
        by_id[d["deployment"]] = d | {"_panel": {}}
    expected = {f"{s}-{b}-{m}-{u}-{seed}" for (s, b), budgets in DESIGN.items() for m in METHODS
                for u in budgets for seed in BUDGETS[u]}
    expected |= {f"{s}-{b}-start-{g}-b{k}" for (s, b) in DESIGN for g in STARTS for k in BLOCKS}
    if set(by_id) != expected:
        missing, extra = sorted(expected - set(by_id)), sorted(set(by_id) - expected)
        raise DataError(f"data/deployments.csv: missing {missing[:3]}, unexpected {extra[:3]}")

    for e in _read(root, "episodes.csv"):
        d = by_id.get(e["deployment"])
        _check(d is not None, e, f"unknown deployment {e['deployment']!r}")
        _check(e["status"] in STATUSES, e, f"unknown status {e['status']!r}")
        try:
            score = float(e["score"])
        except ValueError:
            score = float("nan")
        _check(0 <= score <= 1, e, f"score {e['score']!r} not in [0, 1]")
        _check(e["status"] == "scored" or score == 0, e, f"a {e['status']} episode scores 0")
        _check(d["benchmark"] == "scienceworld" or score in (0, 1), e, f"{d['benchmark']} scores are binary")
        key = (e["task"], _int(e, "repetition"))
        _check(key not in d["_panel"], e, f"duplicate episode {key}")
        d["_panel"][key] = (_int(e, "trial_seed"), e["status"], score)

    panels = {}
    for d in by_id.values():
        n = d["episodes"] = len(d["_panel"])
        _check(n == PANEL[d["benchmark"]], d, f"{d['deployment']}: {n} episodes, expected {PANEL[d['benchmark']]}")
        tasks = panels.setdefault(d["benchmark"], set(d["_panel"]))
        _check(set(d["_panel"]) == tasks, d, f"{d['deployment']}: test panel differs from other deployments")
        values = d["_panel"].values()
        d["score"] = statistics.fmean(score for _, _, score in values)
        d["deployment_failures"] = sum(status == "deployment_failure" for _, status, _ in values)
        d["provider_refusals"] = sum(status == "provider_refusal" for _, status, _ in values)
    for d in runs:
        d = by_id[d["deployment"]]
        start = by_id[f"{d['stack']}-{d['benchmark']}-start-{d['start']}-b{d['block']}"]
        seeds = {key: seed for key, (seed, _, _) in d["_panel"].items()}
        _check(seeds == {key: seed for key, (seed, _, _) in start["_panel"].items()},
               d, f"{d['deployment']}: trial seeds differ from its paired start")
        d["start_score"] = start["score"]
        d["gain"] = statistics.fmean(s - start["_panel"][k][2] for k, (_, _, s) in d["_panel"].items())
    rows = [{k: v for k, v in d.items() if not k.startswith("_")} for d in by_id.values()]
    strip = lambda table: [{k: v for k, v in r.items() if k != "_where"} for r in table]
    return Survey(strip(methods), strip(literature), rows, [r for r in rows if r["kind"] == "run"])


# ---------------------------------------------------------------- rendering

SCORES = [  # derived/scores.csv: (column, description); the deployments.csv columns come first
    *SCHEMA["deployments.csv"][:7],
    ("cap_usd", "Budget cap of the run in US dollars (runs only)."),
    *SCHEMA["deployments.csv"][7:],
    ("episodes", "Number of test episodes."),
    ("score", "Mean episode score, 0 to 1."),
    ("start_score", "Mean score of the paired start deployment, 0 to 1 (runs only)."),
    ("gain", "Mean paired difference between run and start episodes, -1 to 1 (runs only)."),
    ("deployment_failures", "Number of deployment_failure episodes."),
    ("provider_refusals", "Number of provider_refusal episodes."),
]
CAP = {(b, u): cap for b, caps in CAPS.items() for u, cap in zip(BUDGETS, caps)}


def _runs(s: Survey, **match) -> list[dict]:
    return [r for r in s.runs if all(r[k] == v for k, v in match.items())]


def _starts(s: Survey, stack: str, benchmark: str, group: str) -> list[dict]:
    return [d for d in s.deployments if d["kind"] == "start"
            and (d["stack"], d["benchmark"], d["start"]) == (stack, benchmark, group)]


def _pts(rows: list[dict], field: str = "score") -> list[float]:
    return [100 * r[field] for r in rows]


def _mean_sd(values: list[float]) -> str:
    return f"{statistics.fmean(values):.1f} ± {statistics.stdev(values):.1f}"


def _table(header: list[str], rows: list[list[str]], text: int = 1) -> str:
    """Markdown table; the first `text` columns are left-aligned, the rest right-aligned."""
    cells = lambda r: "| " + " | ".join(str(c).replace("|", "\\|") for c in r) + " |"
    rule = "|" + "|".join(":--" if i < text else "--:" for i in range(len(header))) + "|"
    return "\n".join([cells(header), rule, *map(cells, rows)]) + "\n"


def _bold_max(cells: dict, means: dict) -> dict:
    """Bold every cell whose mean ties the column maximum at one decimal."""
    top = max(round(m, 1) for m in means.values())
    return {k: f"**{v}**" if round(means[k], 1) == top else v for k, v in cells.items()}


def _claude_scores(s: Survey) -> str:
    header, columns = ["Method"], []
    for b in BENCHMARKS:
        header += [f"{BENCHMARKS[b]}<br>start"] + [f"${CAP[b, u]}" for u in BUDGETS]
        columns += [(b, u) for u in BUDGETS]
    body = {}
    for b, u in columns:
        cells = {m: _mean_sd(_pts(_runs(s, stack="claude", benchmark=b, budget=u, method=m))) for m in METHODS}
        means = {m: statistics.fmean(_pts(_runs(s, stack="claude", benchmark=b, budget=u, method=m)))
                 for m in METHODS}
        body[b, u] = _bold_max(cells, means)
    rows = []
    for m, (name, group) in METHODS.items():
        row = [name]
        for b in BENCHMARKS:
            row += [_mean_sd(_pts(_starts(s, "claude", b, group)))] + [body[b, u][m] for u in BUDGETS]
        rows.append(row)
    return _table(header, rows)


def _claude_gains(s: Survey) -> str:
    header = ["Method"] + [f"{BENCHMARKS[b]}<br>${CAP[b, u]}" if u == "low" else f"${CAP[b, u]}"
                           for b in BENCHMARKS for u in BUDGETS]
    columns = {}
    for b in BENCHMARKS:
        for u in BUDGETS:
            means = {m: statistics.fmean(_pts(_runs(s, stack="claude", benchmark=b, budget=u, method=m), "gain"))
                     for m in METHODS}
            columns[b, u] = _bold_max({m: f"{v:+.1f}" for m, v in means.items()}, means)
    return _table(header, [[name] + [columns[b, u][m] for b in BENCHMARKS for u in BUDGETS]
                           for m, (name, _) in METHODS.items()])


def _stacks(s: Survey) -> str:
    header, columns = ["Method"], {}
    for st, label in STACKS.items():
        header += [f"{label}<br>start", "Score", "Δ"]
        runs = {m: _runs(s, stack=st, benchmark="tau2", budget="medium", method=m) for m in METHODS}
        means = {m: statistics.fmean(_pts(r)) for m, r in runs.items()}
        gains = {m: statistics.fmean(_pts(r, "gain")) for m, r in runs.items()}
        columns[st] = (_bold_max({m: _mean_sd(_pts(r)) for m, r in runs.items()}, means),
                       _bold_max({m: f"{v:+.1f}" for m, v in gains.items()}, gains))
    rows = []
    for m, (name, group) in METHODS.items():
        row = [name]
        for st in STACKS:
            row += [_mean_sd(_pts(_starts(s, st, "tau2", group))), columns[st][0][m], columns[st][1][m]]
        rows.append(row)
    return _table(header, rows)


def _failures(s: Survey) -> str:
    rows, totals = [], [0, 0, 0, 0]
    for st, b in DESIGN:
        group = [d for d in s.deployments if (d["stack"], d["benchmark"]) == (st, b)]
        counts = [len(group), sum(d["episodes"] for d in group),
                  sum(d["deployment_failures"] for d in group), sum(d["provider_refusals"] for d in group)]
        totals = [t + c for t, c in zip(totals, counts)]
        rows.append([STACKS[st], BENCHMARKS[b], *(f"{c:,}" for c in counts)])
    rows.append(["**All**", "", *(f"**{t:,}**" for t in totals)])
    return _table(["Stack", "Benchmark", "Deployments", "Episodes", "Failed episodes",
                   "Refused episodes"], rows, text=2)


def _decisions(s: Survey) -> str:
    rows = []
    for key, name, definition, _ in DECISIONS:
        count = sum(key in r["decisions"].split(";") for r in s.literature)
        anchor = name.lower().replace(" ", "-")
        rows.append([name, definition[0].upper() + definition[1:], f"[{count}](derived/literature.md#{anchor})"])
    return _table(["Decision", "What the optimizer does", "Works"], rows, text=2)


def _rules(s: Survey) -> str:
    rows = [[f"[{r['name']}]({r['url']})", *(r[key] for key, *_ in DECISIONS)] for r in s.methods]
    return _table(["Method", "Generation", "Admission", "Allocation", "State update", "Recommendation"], rows, text=6)


def _methods(s: Survey) -> str:
    rows = [[f"[{r['name']}]({r['url']})", f"{r['venue']} {r['year']}", "yes" if r["study_method"] else "",
             r["evidence"]] for r in s.methods]
    return _table(["Method", "Published", "In study", "Evidence noted in the survey"], rows, text=4)


def _literature(s: Survey) -> str:
    names = {key: name for key, name, *_ in DECISIONS} | {"interactions": "Interactions among decisions"}
    out = ["# Literature by search decision\n",
           "A work appears under every decision for which "
           "the survey discusses it.\n"]
    for key in TOPICS:
        works = sorted((r for r in s.literature if key in r["decisions"].split(";")),
                       key=lambda r: (r["year"], r["title"].lower()))
        out.append(f"## {names[key]}\n")
        out += [f"- [{r['title']}]({r['url']}). {r['venue']} {r['year']}." for r in works]
        out.append("")
    return "\n".join(out)


def _data_readme(s: Survey) -> str:
    counts = {"methods.csv": len(s.methods), "literature.csv": len(s.literature),
              "deployments.csv": len(s.deployments), "episodes.csv": sum(d["episodes"] for d in s.deployments)}
    out = ["# Data dictionary\n",
           "All files are UTF-8 CSV with a header row.\n"]
    for name, columns in SCHEMA.items():
        out.append(f"## `{name}` ({counts[name]:,} rows)\n")
        out.append(_table(["Column", "Description"], [[f"`{c}`", d] for c, d in columns], text=2))
    out.append(f"## `../derived/scores.csv` ({len(s.deployments):,} rows)\n")
    out.append("Derived from `deployments.csv` and `episodes.csv`; one row per deployment.\n")
    out.append(_table(["Column", "Description"], [[f"`{c}`", d] for c, d in SCORES], text=2))
    return "\n".join(out)


def _scores_csv(s: Survey) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow([c for c, _ in SCORES])
    for d in s.deployments:
        row = d | {"cap_usd": CAP.get((d["benchmark"], d["budget"]), "")}
        writer.writerow([f"{row[c]:.6f}" if isinstance(row.get(c), float) else row.get(c, "")
                         for c, _ in SCORES])
    return buf.getvalue()


def _summary(s: Survey) -> str:
    rows = []
    for st, b in DESIGN:
        group = [d for d in s.deployments if (d["stack"], d["benchmark"]) == (st, b)]
        rows.append([STACKS[st], BENCHMARKS[b], ", ".join(DESIGN[st, b]),
                     sum(d["kind"] == "run" for d in group), sum(d["kind"] == "start" for d in group),
                     f"{sum(d['episodes'] for d in group):,}"])
    design = [[BENCHMARKS[b], PANEL[b], *(f"${c}" for c in CAPS[b])] for b in BENCHMARKS]
    flagged = [[d["deployment"], d["deployment_failures"], d["provider_refusals"]] for d in s.deployments
               if d["deployment_failures"] or d["provider_refusals"]]
    return "\n".join([
        "# Data summary\n",
        "## Deployments and episodes\n", _table(["Stack", "Benchmark", "Budgets", "Runs", "Starts",
                                                  "Episodes"], rows, text=3),
        "## Design\n",
        _table(["Benchmark", "Test episodes per deployment", "Low cap", "Medium cap", "High cap"], design),
        "Optimizer seeds are 101, 202 and 303 at the low and high caps and 101 to 505 at the medium "
        "cap. Every run also had a 24-hour limit. Block k holds the run with seed 101k and one "
        "deployment of each starting harness.\n",
        "## Failures and refusals\n", _failures(s),
        "Deployments with at least one failed or refused episode:\n",
        _table(["Deployment", "Failed episodes", "Refused episodes"], flagged),
    ])


def _splice(readme: str, blocks: dict[str, str]) -> str:
    begins = re.findall(r"<!-- BEGIN (\S+) -->\n", readme)
    ends = re.findall(r"<!-- END (\S+) -->", readme)
    if begins != ends or sorted(begins) != sorted(blocks):
        raise DataError(f"README.md: generated blocks {begins}/{ends}, expected {sorted(blocks)}")
    for name, body in blocks.items():
        pattern = rf"(<!-- BEGIN {re.escape(name)} -->\n).*?(<!-- END {re.escape(name)} -->)"
        readme = re.sub(pattern, lambda m, body=body: m[1] + body + m[2], readme, count=1, flags=re.DOTALL)
    return readme


def build(root: Path | str = ROOT) -> dict[str, bytes]:
    """Validate the data and return every derived file as {relative path: bytes}. Writes nothing."""
    root = Path(root)
    s = load(root)
    readme = (root / "README.md").read_text(encoding="utf-8")
    blocks = {"decisions": _decisions(s), "methods": _rules(s)}
    tables = "\n".join(["# Study results\n",
                         "Test scores are mean ± sample SD in points (×100) across 3, 5 and 3 runs at the low, medium and high caps. Starting scores give the mean ± SD over five matched deployment blocks.\n",
                         "Paired gains are mean differences from each method’s start in points. Bold marks the highest method mean and largest mean gain in each column, including all ties at one decimal. Deployment failures and provider refusals count as zero.\n",
                         "## Claude test scores\n", _claude_scores(s),
                         "## Claude paired gains\n", _claude_gains(s),
                         "## Model stacks on τ²-bench at $160\n", _stacks(s)])
    text = {"README.md": _splice(readme, blocks), "data/README.md": _data_readme(s),
            "derived/literature.md": _literature(s), "derived/scores.csv": _scores_csv(s),
            "derived/methods.md": "# Method evidence\n\n" + _methods(s),
            "derived/results.md": tables, "derived/summary.md": _summary(s)}
    from survey_figures import figures
    return {p: body.encode("utf-8") for p, body in text.items()} | figures(root, s, METHODS, BENCHMARKS, TOPICS)


def _chart_content(body):
    """Compare plotted observations and labels across SVG serializers."""
    from xml.etree import ElementTree as ET
    root = ET.fromstring(body)
    return [(e.tag, e.text, e.get("x"), e.get("y"), e.get("style"))
            for e in root.iter() if e.tag.rsplit("}", 1)[-1] in ("text", "use")]


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv not in ([], ["--check"]):
        print(__doc__, file=sys.stderr)
        return 2
    try:
        outputs = build(ROOT)
    except DataError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    changed = [p for p, body in outputs.items()
               if not (ROOT / p).is_file() or (ROOT / p).read_bytes() != body]
    if argv == ["--check"]:
        stale = []
        for p in changed:
            current = ROOT / p
            if not current.is_file() or not p.endswith(".svg"):
                stale.append(p)
            elif "search-decisions-" in p:
                stale.append(p)
            else:
                if _chart_content(current.read_bytes()) != _chart_content(outputs[p]):
                    stale.append(p)
        print("\n".join(f"stale: {p}" for p in stale) or "all derived files are up to date")
        return 1 if stale else 0
    for p in changed:
        (ROOT / p).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / p).write_bytes(outputs[p])
    print("\n".join(f"wrote {p}" for p in changed) or "all derived files are up to date")
    return 0


if __name__ == "__main__":
    sys.exit(main())
