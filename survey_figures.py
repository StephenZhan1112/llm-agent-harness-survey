"""Render the manuscript diagram, literature map and study comparisons.

The source vector is the paper PDF converted with:
pdftocairo -svg figures/source/search-decisions.pdf figures/source/search-decisions.svg
"""
import io
import re
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

PALETTES = {
    "light": ("#ffffff", "#191919", "#666666", "#e7e7e7",
              ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")),
    "dark": ("#191919", "#efefef", "#9c9c9c", "#303030",
             ("#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263")),
}
TOPIC_NAMES = ("Generation", "Admission", "Allocation", "State update", "Recommendation", "Interactions")


def diagram_theme(svg, mode):
    bg, ink, secondary, _, _ = PALETTES[mode]
    if mode == "dark":
        def recolor(match):
            red = float(match[1].split("%")[0])
            if red == 100:
                return bg
            if red > 93:
                return "#23272c"
            if red > 88:
                return "#344456"
            if red > 80:
                return "#373c41"
            return secondary if red >= 27 else ink
        svg = re.sub(r"rgb\(([^)]+)\)", recolor, svg)
    return svg.replace("</defs>", f'</defs>\n<rect width="100%" height="100%" fill="{bg}"/>').encode()


def literature(s, topics, methods, theme):
    _, ink, secondary, grid, palette = theme
    colors = dict(zip(methods, palette))
    study = {r["id"]: r["study_method"] for r in s.methods if r["study_method"]}
    rows = sorted(s.literature, key=lambda r: r["name"].casefold())
    split = (len(rows) + 1) // 2
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.7))
    fig.subplots_adjust(left=.19, right=.98, bottom=.16, top=.81, wspace=.85)
    fig.text(.02, .96, "Which decisions does each work address?", size=17, weight="bold", va="top")
    fig.text(.02, .898, "Each dot marks a discussion in the survey. A work can appear in several columns.", color=secondary)
    for ax, subset in zip(axes, (rows[:split], rows[split:])):
        ax.set(xlim=(-.5, 5.5), ylim=(split - .5, -.5))
        ax.set_yticks(range(len(subset)), [r["name"] for r in subset], size=9)
        ax.set_xticks(range(6), ["Gen.", "Adm.", "Alloc.", "State", "Rec.", "Inter."], size=9)
        ax.xaxis.tick_top()
        ax.grid(axis="x", color=grid, linewidth=.6)
        for y, row in enumerate(subset):
            color = colors.get(study.get(row["id"]), secondary)
            ax.scatter([topics.index(t) for t in row["decisions"].split(";")],
                       [y] * len(row["decisions"].split(";")), facecolor=color, edgecolor=ink, linewidth=.45, s=19, zorder=3)
    work_names = {study[r["id"]]: r["name"] for r in rows if r["id"] in study}
    legend = [(work_names[m], colors[m]) for m in methods if m in work_names]
    handles = [Line2D([], [], ls="", marker="o", markersize=5, markeredgewidth=.45,
                      markerfacecolor=color, markeredgecolor=ink, label=label)
               for label, color in [*legend, ("Other works", secondary)]]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9,
               columnspacing=1.65, handletextpad=.3, bbox_to_anchor=(.5, .012))
    return fig


def comparison(s, methods, benchmarks, theme, stacks=False):
    bg, ink, secondary, grid, colors = theme
    panels = {"claude": "Claude", "gpt": "GPT-5.6", "qwen": "Qwen3"} if stacks else benchmarks
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 5), sharey=True)
    fig.subplots_adjust(left=.135, right=.985, top=.72, bottom=.19, wspace=.18)
    title = "Gain over each method's own start" if stacks else "Delivered quality at three budget caps"
    subtitle = ("τ²-bench  /  $160 cap  /  five runs per method and stack" if stacks else
                "Claude  /  mean test score  /  three runs at low and high caps, five at medium")
    fig.text(.02, .965, title, size=18, va="top", weight="bold")
    fig.text(.02, .864, subtitle, color=secondary)
    for ax, (key, label) in zip(axes, panels.items()):
        ax.set_title(label, loc="left", pad=9, size=12, weight="bold")
        ax.set_yticks(range(len(methods)), [v[0] for v in methods.values()], size=9)
        ax.set_ylim(len(methods) - .45, -.55)
        ax.grid(axis="x", color=grid, linewidth=.7)
        if stacks:
            runs = [r for r in s.runs if r["stack"] == key and r["benchmark"] == "tau2" and r["budget"] == "medium"]
            ax.set_xlim(-30, 56)
            ax.set_xticks([-20, 0, 20, 40])
            ax.axvline(0, color=secondary, lw=.8)
        else:
            runs = [r for r in s.runs if r["stack"] == "claude" and r["benchmark"] == key]
            ax.set_xlim(48, 103)
            ax.set_xticks([50, 60, 70, 80, 90, 100])
        for i, method in enumerate(methods):
            group = [r for r in runs if r["method"] == method]
            if stacks:
                values = [100 * r["gain"] for r in group]
                ax.scatter(values, [i] * len(values), s=16, facecolor=bg,
                           edgecolor=colors[i], lw=1, zorder=2)
                mean = statistics.mean(values)
                ax.scatter(mean, i, marker="D", s=26, facecolor=colors[i], edgecolor=ink, lw=.55, zorder=3)
                if method in ("opro", "ace"):
                    ax.annotate(f"{mean:+.1f}".replace("-", "−"), (mean, i), xytext=(4, 5),
                                textcoords="offset points", fontsize=7, color=ink)
            else:
                cap_points = []
                for budget, mark, offset in zip(("low", "medium", "high"), ("o", "s", "^"), (-.21, 0, .21)):
                    value = statistics.mean(100 * r["score"] for r in group if r["budget"] == budget)
                    cap_points.append((value, i + offset))
                    ax.scatter(value, i + offset, marker=mark, s=22, facecolor=colors[i], edgecolor=ink, lw=.55, zorder=3)
                    if (key, method, budget) in {("scienceworld", "shinkaevolve", "high"), ("tau2", "miprov2", "low")}:
                        ax.annotate(f"{value:.1f}".replace("-", "−"), (value, i + offset), xytext=(5, 0),
                                    va="center", ha="left", textcoords="offset points", fontsize=7)
                scores, positions = zip(*sorted(cap_points))
                ax.plot(scores, positions, color=secondary, linewidth=.75, zorder=2)
    markers = (("o", "Individual run", bg), ("D", "Mean", secondary)) if stacks else (
        ("o", "Low cap", secondary), ("s", "Medium cap", secondary), ("^", "High cap", secondary))
    handles = [Line2D([], [], ls="", marker=m, markersize=5, markeredgewidth=.7,
                      markeredgecolor=ink, markerfacecolor=fill, label=label) for m, label, fill in markers]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.125, .012), ncol=len(handles),
               frameon=False, handletextpad=.25, columnspacing=1.4, fontsize=9)
    fig.text(.98, .045, "Paired gain (points)" if stacks else "Delivered test score (points)", ha="right", color=secondary)
    return fig


def figures(root, survey, methods, benchmarks, topics):
    original = (root / "figures/source/search-decisions.svg").read_text()
    out = {}
    for mode, theme in PALETTES.items():
        bg, ink, secondary, _, _ = theme
        out[f"figures/search-decisions-{mode}.svg"] = diagram_theme(original, mode)
        with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10,
                             "figure.facecolor": bg, "axes.facecolor": bg, "text.color": ink,
                             "xtick.color": secondary, "ytick.color": ink, "axes.labelcolor": ink,
                             "xtick.major.size": 0, "ytick.major.size": 0, "svg.fonttype": "path",
                             "svg.hashsalt": "survey", **{f"axes.spines.{side}": False for side in
                                                         ("left", "right", "top", "bottom")}}):
            for name, fig in (("literature", literature(survey, topics, methods, theme)),
                              ("budgets", comparison(survey, methods, benchmarks, theme)),
                              ("stacks", comparison(survey, methods, benchmarks, theme, stacks=True))):
                buf = io.BytesIO()
                fig.savefig(buf, format="svg", metadata={"Date": None, "Creator": None})
                out[f"figures/{name}-{mode}.svg"] = re.sub(rb"[ \t]+\n", b"\n", buf.getvalue())
                plt.close(fig)
    return out
