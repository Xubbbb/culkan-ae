"""Puts new measurements next to the paper: each figure, each number in section 7, and each setup."""
import base64
import datetime
import html
import importlib.util
import json
from pathlib import Path

from .claims import all_claims
from .places import REPOSITORY
from .plan import EXPERIMENTS, GPUS
from .tables import read_csv

IN_THE_PAPER = REPOSITORY / "results"
NAMES = {experiment.FOLDER: f"{name} ({GPUS[gpu]})" for gpu, experiments in EXPERIMENTS.items() for name, experiment in experiments.items()}
NO_MATPLOTLIB = "Without Matplotlib, there are no figures. This installs it: sudo apt install python3-matplotlib"

STYLE = """
body { font: 15px/1.5 system-ui, sans-serif; color: #252a30; max-width: 1080px; margin: 2em auto; padding: 0 1em; }
table { border-collapse: collapse; width: 100%; margin: 0.5em 0 1.5em; font-size: 14px; }
th, td { text-align: left; padding: 3px 10px 3px 0; border-bottom: 1px solid #e4e6e9; vertical-align: top; }
td.number { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
tr.sentence td { padding-top: 12px; font-style: italic; }
.good { color: #1d6b45; } .bad { color: #b3261e; font-weight: 600; }
.pair { display: flex; gap: 2em; flex-wrap: wrap; } .pair figure { margin: 0; flex: 1 1 440px; }
.pair img { width: 100%; } figcaption { color: #626a73; font-size: 13px; }
summary { cursor: pointer; }
"""


def experiments_in(folder):
    """The experiments that have run, with their results in this folder"""
    return [experiment for experiments in EXPERIMENTS.values() for experiment in experiments.values()
            if (folder / experiment.FOLDER / "raw/runs.csv").exists()]


def can_draw():
    return importlib.util.find_spec("matplotlib") is not None


def make_tables_and_figures(folder):
    for experiment in experiments_in(folder):
        experiment.make_tables(folder / experiment.FOLDER)
    if can_draw():
        from . import figures
        figures.save(folder, folder / "figures")
    else:
        print(NO_MATPLOTLIB)


# ---- The paper itself ----


def check_paper(repository):
    """Do the results in results/ give the paper's numbers? This also draws its figures, and writes CLAIMS.md."""
    make_tables_and_figures(IN_THE_PAPER)
    sections = all_claims(IN_THE_PAPER)
    failures = 0
    for title, claims in sections.items():
        print(title)
        for claim in claims:
            failures += not claim.is_as_printed()
            value = "none" if claim.value is None else f"{claim.value:.{claim.digits + 2}f}"
            print(f"  {'ok  ' if claim.is_as_printed() else 'FAIL'} {claim.what:<72} paper {claim.paper:<8g} data {value}")
    if can_draw():
        print("\nThe figures are in results/figures")
        write_map(repository / "CLAIMS.md", sections)
    count = sum(map(len, sections.values()))
    print(f"\n{f'All {count} numbers match the paper.' if not failures else f'{failures} of {count} numbers do not match the paper.'}")
    return bool(failures)


def write_map(file, sections):
    """CLAIMS.md: from each figure and number of the paper to its data"""
    from .figures import FIGURES
    lines = ["# From the paper to the data", "",
             "`python3 reproduce.py --paper` writes this file, and draws the figures from the data in `results/`.", "", "## Figures", "",
             "| Figure | What it shows | Experiment | Data in `results/` | Plot |", "| --- | --- | --- | --- | --- |"]
    for each in FIGURES:
        experiments = ", ".join(dict.fromkeys(NAMES[data.split("/")[0]] for data in each.data))
        data = "<br>".join(f"[`{data}`](results/{data})" for data in each.data)
        lines.append(f"| {each.number}. {each.title} | {each.shows} | {experiments} | {data} | [PDF](results/figures/figure-{each.number}.pdf), "
                     f"[PNG](results/figures/figure-{each.number}.png) |")
    lines += ["", "## Numbers in the text", "",
              "Each sentence of section 7 with measured numbers, and how each of them follows from the data. New measurements may differ from "
              "the paper as much as the last column says. `experiments/ae/claims.py` has the exact computation."]
    for title, claims in sections.items():
        lines += ["", f"### {title}", "", "| | Paper | Data | A new run may differ by |", "| --- | ---: | ---: | ---: |"]
        sentence = None
        for claim in claims:
            if claim.sentence != sentence:
                sentence = claim.sentence
                files = ", ".join(f"[`{each}`](results/{each})" for each in dict.fromkeys(
                    each for other in claims if other.sentence == sentence for each in other.files))
                lines.append(f"| **{sentence}** <br> {files} | | | |")
            lines.append(f"| {claim.what} | {claim.paper:.{claim.digits}f} | {claim.value:.{claim.digits + 1}f} | {number(claim.allowed)} |")
    file.write_text("\n".join(lines) + "\n")


def number(value):
    """With two digits, but never like 2e+02"""
    return f"{value:.0f}" if value >= 10 else f"{value:.2g}"


# ---- New measurements ----


def difference(paper, now, name, metric):
    """Is the new median within the paper's range? If not, how far is it outside?"""
    value, lowest, highest = float(now[name]), float(paper[name + "_min"]), float(paper[name + "_max"])
    nearest = min(max(value, lowest), highest)
    distance = abs(value - nearest) if metric.in_points else 100 * abs(value - nearest) / (nearest or 1)
    if distance < (0.5 if metric.in_points else 1):
        return "same"
    better = (value > highest) == metric.more_is_better
    return f"{'better' if better else 'worse'} by {distance:.1f}{' points' if metric.in_points else '%'}"


def setups(experiment, folder):
    """One row for each setup and metric that both have: names, the paper's values, the new ones, and the difference"""
    paper, now = ({tuple(row[key] for key in experiment.KEYS): row for row in read_csv(where / experiment.FOLDER / "derived/each_setup.csv")}
                  for where in (IN_THE_PAPER, folder))
    for setup in paper:
        for name, metric in experiment.METRICS.items():
            if setup in now and paper[setup][name] and now[setup][name]:
                values = ["{} ({} to {})".format(*(f"{float(row[name + end]):.{metric.digits}f}" for end in ("", "_min", "_max")))
                          for row in (paper[setup], now[setup])]
                yield ", ".join(setup), metric.title, *values, difference(paper[setup], now[setup], name, metric)


def row(*cells, kind=""):
    return f"<tr{f' class={kind}' if kind else ''}>" + "".join(cells) + "</tr>"


def cell(what, kind=""):
    return f"<td{f' class={kind}' if kind else ''}>{html.escape(str(what))}</td>"


def picture(file):
    return f"data:image/png;base64,{base64.b64encode(file.read_bytes()).decode()}"


def warnings(folder, measured):
    """What is missing or went wrong? The paper's results have the same runs, so they tell how many there should be."""
    for gpu, experiments in EXPERIMENTS.items():
        for name, experiment in experiments.items():
            if experiment not in measured and any(other in measured for other in experiments.values()):
                yield f"{name} has not been measured."
    for experiment in measured:
        runs, all_runs = (read_csv(where / experiment.FOLDER / "raw/runs.csv") for where in (folder, IN_THE_PAPER))
        good = sum(not run["problem"] for run in runs)
        if good < len(all_runs):
            yield f"{NAMES[experiment.FOLDER]} is not complete: {good} of {len(all_runs)} runs are good. The same command does the others."
        yield from (f"{NAMES[experiment.FOLDER]}, {run['name']}: {run['problem']}" for run in runs if run["problem"])


def write(folder):
    """Writes report.html into the folder with new measurements, and says in short what it shows."""
    folder = Path(folder).resolve()
    measured = experiments_in(folder)
    if not measured:
        raise SystemExit(f"There are no measurements in {folder}")
    make_tables_and_figures(folder)
    page = [f"<!DOCTYPE html><html lang=en><meta charset=utf-8><title>Culkan: paper and new measurements</title><style>{STYLE}</style>",
            "<h1>Culkan: the paper and new measurements</h1>"]
    facts = [json.loads((folder / experiment.FOLDER / "raw/provenance.json").read_text()) for experiment in measured]
    page.append(f"<p>{html.escape(', '.join(NAMES[experiment.FOLDER] for experiment in measured))}<br>Measured on: " + html.escape("; ".join(dict.fromkeys(
        f"{each['gpu']} with driver {each['driver']}" for each in facts))) + f"<br>Report of {datetime.date.today()}</p>")

    sections = all_claims(folder)
    count = sum(map(len, sections.values()))
    sections = {title: [claim for claim in claims if claim.value is not None] for title, claims in sections.items()}
    new = sum(map(len, sections.values()))
    good = sum(claim.is_reproduced() for claims in sections.values() for claim in claims)
    summary = f"{good} of the {new} numbers that were measured are reproduced within the allowed variation."
    if new < count:
        summary += f" The other {count - new} numbers of section 7 need another GPU, or runs that are missing."
    page.append(f"<p><b>{summary}</b></p>")
    if found := list(warnings(folder, measured)):
        page += ["<ul class=bad>", *(f"<li>{html.escape(warning)}" for warning in found), "</ul>"]
    else:
        page.append("<p>All runs of these experiments are there, and did what they should.</p>")

    if can_draw():
        from .figures import FIGURES
        page.append("<h2>Figures</h2>")
        for each in FIGURES:
            if not any((folder / data).exists() for data in each.data):
                continue
            page.append(f"<h3>Figure {each.number}: {html.escape(each.title)}</h3><p>{html.escape(each.shows)}</p><div class=pair>")
            for where, caption in ((IN_THE_PAPER, "In the paper"), (folder, "New")):
                file = where / f"figures/figure-{each.number}.png"
                image = f"<img src='{picture(file)}'>" if file.exists() else "<p>The experiment is not complete.</p>"
                page.append(f"<figure>{image}<figcaption>{caption}</figcaption></figure>")
            page.append("</div>")

    page.append("<h2>Numbers in the text</h2>")
    for title, claims in sections.items():
        if claims:
            page.append(f"<h3>{html.escape(title)}</h3><table>" + row("<th>", "<th>Paper", "<th>New", "<th>May differ by", "<th>"))
            sentence = None
            for claim in claims:
                if claim.sentence != sentence:
                    sentence = claim.sentence
                    page.append(row(f"<td colspan=5>{html.escape(sentence)}</td>", kind="sentence"))
                ok = claim.is_reproduced()
                page.append(row(cell(claim.what), cell(f"{claim.paper:.{claim.digits}f}", "number"), cell(f"{claim.value:.{claim.digits}f}", "number"),
                                cell(number(claim.allowed), "number"), cell("reproduced" if ok else "different", "good" if ok else "bad")))
            page.append("</table>")

    page.append("<h2>All setups</h2><p>Medians, with the lowest and the highest run. The last column says whether the new median is within the "
                "paper's range, or how far it is outside.</p>")
    for experiment in measured:
        page.append(f"<details><summary>{html.escape(NAMES[experiment.FOLDER])}</summary><table>" + row("<th>Setup", "<th>", "<th>Paper", "<th>New", "<th>"))
        page += [row(*map(cell, each)) for each in setups(experiment, folder)]
        page.append("</table></details>")
    (folder / "report.html").write_text("\n".join(page) + "\n", encoding="utf-8")

    for title, claims in sections.items():
        for claim in claims:
            if not claim.is_reproduced():
                print(f"  different: {title.split()[0]} {claim.what}: {claim.paper:g} in the paper, now {claim.value:.{claim.digits}f}")
    print(*(f"  {warning}" for warning in found), summary, f"The complete comparison is in {folder}/report.html", sep="\n")
    return 0
