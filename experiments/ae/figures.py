"""Draws the figures of section 7 from the results of the experiments.

Each figure is a function that gets the folder with the results. If an experiment has not run, its panels stay empty. All
sizes are in points, and a figure is as wide as a column of the paper.
"""
import math
from dataclasses import dataclass
from typing import Callable

import matplotlib
from matplotlib import font_manager, patheffects
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from .claims import BALANCED
from .tables import read_csv

WIDTH = 240
GRAY, BLUE, GREEN, INK, GRID, LIMIT = "#B8BCC3", "#86ABC5", "#286B68", "#252A30", "#E4E6E9", "#626A73"
FONTS = {font.name for font in font_manager.fontManager.ttflist}
matplotlib.rcParams.update({
    "font.family": "Linux Libertine O" if "Linux Libertine O" in FONTS else "STIXGeneral",  # as in the paper, or a similar one
    "mathtext.fontset": "stix", "font.size": 7.5, "text.color": INK, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "axes.linewidth": 0.45, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": 7, "ytick.labelsize": 7, "xtick.major.size": 1.4,
    "ytick.major.size": 1.4, "xtick.major.width": 0.4, "ytick.major.width": 0.4, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
    "hatch.linewidth": 0.5,
    "path.effects": [patheffects.Normal()],  # This draws all text as outlines, so that no PDF viewer needs the fonts.
})

# How each kind of setup looks: its color, and the pattern on it
BASELINE, REDIRECT, REDIRECT_PLAIN, FULL, FULL_LARGE = (GRAY, None), (BLUE, "/////"), (BLUE, None), (GREEN, None), (GREEN, "-----")
GRAPHICS = {"color": BLUE, "linewidth": 0.9, "marker": "o", "markersize": 2.6}
CUDA = {"color": GREEN, "linewidth": 0.9, "marker": "s", "markersize": 2.4, "linestyle": (0, (3, 1.2))}


class Plot:
    """A figure, and what is outside of its panels"""

    def __init__(self, height):
        self.figure, self.height = Figure(figsize=(WIDTH / 72, height / 72)), height
        self.canvas = FigureCanvasAgg(self.figure)

    def text(self, x, y, what, **style):
        self.figure.text(x / WIDTH, y / self.height, what, **{"ha": "center", "va": "center"} | style)

    def title(self, x, y, letter, what):
        """With the letter in bold"""
        name = self.figure.text(0, y / self.height, f"({letter})", weight="bold", ha="left", va="center")
        rest = self.figure.text(0, y / self.height, what, ha="left", va="center")
        widths = [part.get_window_extent(self.canvas.get_renderer()).width * 72 / self.figure.dpi for part in (name, rest)]
        start = x - (sum(widths) + 2) / 2
        name.set_x(start / WIDTH)
        rest.set_x((start + widths[0] + 2) / WIDTH)

    def swatch(self, x, y, look, label):
        color, pattern = look
        place = dict(xy=(x / WIDTH, (y - 2.4) / self.height), width=7 / WIDTH, height=4.8 / self.height, transform=self.figure.transFigure)
        if pattern:
            self.figure.add_artist(Rectangle(**place, facecolor=color, edgecolor="white", linewidth=0, hatch=pattern))
        self.figure.add_artist(Rectangle(**place, facecolor="none" if pattern else color, edgecolor=INK, linewidth=0.35))
        self.text(x + 10, y, label, ha="left")

    def stroke(self, x, y, style, label):
        self.figure.add_artist(matplotlib.lines.Line2D([x / WIDTH, (x + 13) / WIDTH], [y / self.height] * 2, **style))
        self.text(x + 17, y, label, ha="left")

    def panel(self, x, y, width, height, **limits):
        axes = self.figure.add_axes([x / WIDTH, y / self.height, width / WIDTH, height / self.height])
        axes.grid(axis="y", color=GRID, linewidth=0.35)
        axes.set(**limits)
        return axes


def bars(axes, look, xs, width, values, lows=None, highs=None):
    color, pattern = look
    if pattern:
        axes.bar(xs, values, width, color=color, edgecolor="white", linewidth=0, hatch=pattern)
    axes.bar(xs, values, width, color="none" if pattern else color, edgecolor=INK, linewidth=0.35)
    if lows:
        errors = [[max(0, value - low) for value, low in zip(values, lows)], [max(0, high - value) for value, high in zip(values, highs)]]
        axes.errorbar(xs, values, errors, fmt="none", ecolor=INK, elinewidth=0.45, capsize=1, capthick=0.45)


def line(axes, style, xs, values, lows=None, highs=None):
    if lows:
        axes.fill_between(xs, lows, highs, color=style["color"], alpha=0.25, linewidth=0)
    axes.plot(xs, values, clip_on=False, zorder=3, **style)


def limit(axes, y, color=LIMIT, style=(0, (3, 2))):
    axes.axhline(y, color=color, linewidth=0.6, linestyle=style, zorder=2)


def empty(axes):
    axes.text(0.5, 0.5, "not measured", transform=axes.transAxes, ha="center", va="center", color=LIMIT)


def by(rows, *keys):
    return {tuple(row[key] for key in keys): row for row in rows}


def ends(rows, metric, unit=1):
    """The medians, the lowest and the highest values"""
    return [[float(row[metric + end]) / unit for row in rows] for end in ("", "_min", "_max")]


# ---- Section 7.2 ----

SCENES = (("vertex", "Vertex-bound"), ("fragment", "Fragment-bound"))


def ablation(results):
    rows = by(read_csv(results / "micro-rtx4090/derived/each_setup.csv"), "scene", "setup")
    arms = (("time-sharing", BASELINE), ("redirect-only", REDIRECT), ("q9", FULL), ("q42", FULL_LARGE))
    plot = Plot(100)
    for x, y, look, label in ((28, 95, BASELINE, "Baseline"), (140, 95, REDIRECT, "Redirect-only"),
                              (28, 85, FULL, "Partition ($q=9$)"), (140, 85, FULL_LARGE, "Partition ($q=42$)")):
        plot.swatch(x, y, look, label)
    plot.text(4, 41, "Throughput / solo", rotation=90)
    for k, (scene, title) in enumerate(SCENES):
        plot.title(74 + 112 * k, 75, "ab"[k], title)
        axes = plot.panel(24 + 112 * k, 11, 100, 57, xlim=(-0.5, 1.5), ylim=(0, 1.05), xticks=(0, 1), yticks=(0, .5, 1))
        axes.set_xticklabels(("Graphics", "CUDA"), fontsize=7.5)
        axes.set_yticklabels(("0", "0.5", "1"))
        for i, (arm, look) in enumerate(arms if rows else ()):
            sides = [[float(rows[scene, arm][f"{side}_pct{end}"]) / 100 for side in ("graphics", "cuda")] for end in ("", "_min", "_max")]
            bars(axes, look, [x + 0.18 * (i - 1.5) for x in (0, 1)], 0.16, *sides)
        if not rows:
            empty(axes)
    return plot.figure


def quota_sensitivity(results):
    rows = [row for row in read_csv(results / "micro-rtx4090/derived/each_setup.csv") if row["setup"][1:].isdigit()]
    plot = Plot(103)
    plot.stroke(66, 98, GRAPHICS, "Graphics")
    plot.stroke(140, 98, CUDA, "CUDA")
    plot.text(4, 48, "Throughput / solo", rotation=90)
    plot.text(132, 4, "Compute quota $q$ (TPCs)")
    for k, (scene, title) in enumerate(SCENES):
        plot.title(74 + 112 * k, 87, "ab"[k], title)
        axes = plot.panel(24 + 112 * k, 21, 100, 60, xlim=(0, 54), ylim=(0, 1.05), xticks=BALANCED["RTX 4090"], yticks=(0, .5, 1))
        axes.set_yticklabels(("0", "0.5", "1"))
        of_scene = sorted((row for row in rows if row["scene"] == scene), key=lambda row: int(row["setup"][1:]))
        quotas = [int(row["setup"][1:]) for row in of_scene]
        for share in ([quota / 64 for quota in quotas], [1 - quota / 64 for quota in quotas]):
            axes.plot(quotas, share, color="#A6A6A6", linewidth=0.6)
        for side, style in (("graphics", GRAPHICS), ("cuda", CUDA)):
            line(axes, style, quotas, *ends(of_scene, f"{side}_pct", 100))
        if not of_scene:
            empty(axes)
    return plot.figure


def transitions(results):
    rows = read_csv(results / "micro-rtx4090/derived/traces.csv")
    plot = Plot(152)
    plot.swatch(52, 147, ("#DBE6EE", None), "Requested $q=42$")
    plot.swatch(140, 147, ("#DFE1E4", None), "Intra-SM")
    plot.text(4, 78, "GPU frame duration (ms)", rotation=90)
    plot.text(132, 4, "Measured frame index")
    for k, (scene, change, title) in enumerate((("vertex", "quota", "Vertex: quota"), ("vertex", "mode", "Vertex: mode"),
                                               ("fragment", "quota", "Fragment: quota"), ("fragment", "mode", "Fragment: mode"))):
        x, y = 24 + 112 * (k % 2), 84 - 63 * (k // 2)
        plot.title(x + 50, y + 50, "abcd"[k], title)
        axes = plot.panel(x, y, 100, 44, xlim=(0, 150), xticks=(0, 60, 120))
        frames = [row for row in rows if (row["scene"], row["change"]) == (scene, change)]
        if not frames:
            empty(axes)
            continue
        times = [float(row["gpu_ms"]) for row in frames]
        for i, row in enumerate(frames):
            if (row["quota"] == "42") if change == "quota" else row["mode"] == "intra-sm":
                axes.axvspan(i, i + 1, color="#DBE6EE" if change == "quota" else "#DFE1E4", linewidth=0, zorder=0)
            if row["after_change"] == "1":
                axes.axvline(i, color=LIMIT, linewidth=0.4, linestyle=(0, (4, 3)))
        axes.plot(times, color=GREEN, linewidth=0.7)
        step = next(step for step in (10, 20, 50, 100, 200) if max(times) / step <= 5)
        top = math.ceil(1.05 * max(times) / step) * step
        axes.set(ylim=(0, top), yticks=range(0, top + 1, 2 * step))
    return plot.figure


# ---- Section 7.3 ----


def simulation(results):
    plot = Plot(86)
    for x, look, label in ((40, BASELINE, "Baseline"), (95, REDIRECT, "Redirect-only"), (163, FULL, "Culkan-full")):
        plot.swatch(x, 81, look, label)
    plot.text(4, 38, "Throughput (ksteps/s)", rotation=90)
    scenes = ("PickCube-v1", "PushCube-v1", "StackCube-v1", "PickSingleYCB-v1")
    for k, (gpu, title, quota, top, ticks) in enumerate((("rtx4090", "RTX 4090", "q9", 26, (0, 10, 20)), ("a800", "A800", "q5", 13, (0, 4, 8, 12)))):
        x = 22 + 113 * k
        plot.title(x + 51, 70, "ab"[k], title)
        axes = plot.panel(x, 11, 102, 52, xlim=(-0.55, 3.55), ylim=(0, top), xticks=range(4), yticks=ticks)
        axes.set_xticklabels("ABCD")
        rows = by(read_csv(results / f"simulation-{gpu}/derived/each_setup.csv"), "scene", "setup")
        for i, (setup, look) in enumerate((("time-sharing", BASELINE), ("redirect-only", REDIRECT), (quota, FULL)) if rows else ()):
            of_setup = [rows[scene, setup] for scene in scenes]
            bars(axes, look, [each + 0.25 * (i - 1) for each in range(4)], 0.225, *ends(of_setup, "steps_per_s", 1000))
            for each, row in enumerate(of_setup if setup == quota else ()):
                axes.text(each + 0.16, float(row["steps_per_s_max"]) / 1000 + 0.01 * top, f"{float(row['speedup']):.2f}×",
                          ha="center", va="bottom", fontsize=6.5)
        if not rows:
            empty(axes)
    return plot.figure


# ---- Section 7.4 ----


def driving(results):
    plot = Plot(97)
    plot.text(4, 47, "CDF", rotation=90)
    plot.text(130, 4, "Inference latency (ms)")
    first, last, budget = 26, 46, 33.33
    axes = plot.panel(24, 21, 212, 52, xlim=(first, last), ylim=(0, 1.02), xticks=(30, 35, 40, 45), yticks=(0, .5, 1))
    axes.set_yticklabels(("0", "0.5", "1"))
    axes.axvline(budget, color=LIMIT, linewidth=0.6, linestyle=(0, (3, 2)), ymax=0.98)
    axes.text(budget - 0.25, 0.72, "33.33-ms\nbudget", ha="right", va="center", fontsize=7)
    times = {}
    for row in read_csv(results / "driving-orin/raw/times-heavy.csv"):
        if row["task"] == "perception":
            _, setup, run = row["tag"].split("/")
            times.setdefault(setup, {}).setdefault(run, []).append(float(row["latency_ms"]))
    if not times:
        empty(axes)
        return plot.figure
    best = next(row["way"] for row in read_csv(results / "driving-orin/derived/each_setup.csv")
                if (row["load"], row["setup"]) == ("heavy", "best-time-sharing"))
    grid = [first + (last - first) * i / 1000 for i in range(1001)]
    for i, (setup, color, dashes, label) in enumerate((("time-sharing", "#9B9FA5", (0, (3, 1.5)), "Baseline"), (best, "#5C5F64", (0, (0.8, 1.2)), "Tuned slice"),
                                                       ("redirect-only", BLUE, (0, (3, 1.2, 0.8, 1.2)), "Redirect-only"), ("q4", GREEN, "-", "Culkan-full"))):
        runs = times[setup].values()
        shares = [[sum(time <= x for time in run) / len(run) for run in runs] for x in grid]
        pooled = [time for run in runs for time in run]
        axes.fill_between(grid, [min(share) for share in shares], [max(share) for share in shares], color=color, alpha=0.25, linewidth=0)
        axes.plot(grid, [sum(time <= x for time in pooled) / len(pooled) for x in grid], color=color, linestyle=dashes, linewidth=1.1)
        late = 100 * sum(time > budget for time in pooled) / len(pooled)
        x, y = ((24, 92), (24, 82), (136, 92), (136, 82))[i]
        plot.stroke(x, y, {"color": color, "linestyle": dashes, "linewidth": 1.1}, f"{label} ({late:.1f}%)")
    return plot.figure


# ---- Section 7.5 ----


def gaming(results):
    plot = Plot(133)
    for x, look, label in ((36, BASELINE, "Baseline"), (92, REDIRECT_PLAIN, "Redirect-only"), (164, FULL, "Culkan-full")):
        plot.swatch(x, 128, look, label)
    for k, title in enumerate(("Frames (%) ↑", "P99 (ms) ↓", "Prefill (ktok/s)")):
        plot.title(56 + 76 * k, 117, "abc"[k], title)
    of_4090 = by((row for row in read_csv(results / "gaming-rtx4090/derived/each_setup.csv") if row["workload"] == "demanding"), "model", "setup")
    of_a800 = by(read_csv(results / "gaming-a800/derived/each_setup.csv"), "model", "setup")
    for k, (rows, models, labels, gpu, weights, quota, metrics) in enumerate((
            (of_4090, ("Qwen2.5-1.5B", "Qwen2.5-7B"), ("1.5B", "7B"), "RTX 4090", "4-bit", "q9", ("frames_in_time_pct", "frame_ms_p99")),
            (of_a800, ("7B fp16", "14B fp16"), ("7B", "14B"), "A800", "16-bit", "q12", ("frames_rendered_pct", "latency_ms_p99")))):
        y = 69 - 58 * k
        plot.text(4, y + 20, f"{gpu} ({weights})", rotation=90)
        for i, (metric, unit, top, ticks) in enumerate(((metrics[0], 1, 110, (0, 50, 100)), (metrics[1], 1, 40, (0, 20, 40)),
                                                        ("tokens_per_s", 1000, *((24, (0, 10, 20)) if k == 0 else (8, (0, 4, 8)))))):
            axes = plot.panel(25 + 76 * i, y, 62, 41, xlim=(-0.6, 1.6), ylim=(0, top), xticks=(0, 1), yticks=ticks)
            axes.set_xticklabels(labels)
            if i == 1:
                limit(axes, 16.667)
            for j, (setup, look) in enumerate((("time-sharing", BASELINE), ("redirect-only", REDIRECT_PLAIN), (quota, FULL)) if rows else ()):
                bars(axes, look, [x + 0.25 * (j - 1) for x in (0, 1)], 0.215, *ends([rows[model, setup] for model in models], metric, unit))
            if not rows:
                empty(axes)
    return plot.figure


# ---- Section 7.6 ----


def height(percent):
    """Where a share of late jobs is on the vertical axis: linear up to 0.1%, logarithmic above"""
    return percent * 10 if percent <= .1 else math.log10(percent) + 2


def late_jobs(axes):
    axes.set(ylim=(0, 4.15), yticks=(0, 2, 3, 4))
    axes.set_yticklabels(("0", "1", "10", "100"))


TASKS = (("late_frames_pct", "Rendering", 1, BLUE), ("late_perception_pct", "Perception", 5, GREEN))
LOADS = (("6.4 ms", "Nominal"), ("7.2 ms", "Heavy"))


def deadlines(results):
    rows = read_csv(results / "vr-rtx4090/derived/each_run.csv")
    plot = Plot(89)
    for x, look, label in ((30, BASELINE, "Baseline"), (88, REDIRECT, "Redirect-only"), (160, FULL, "Culkan ($q=20$)")):
        plot.swatch(x, 84, look, label)
    plot.text(4, 37, "Late jobs (%)", rotation=90)
    for k, (metric, title, most, _) in enumerate(TASKS):
        plot.title(75 + 112 * k, 73, "ab"[k], title)
        axes = plot.panel(26 + 112 * k, 12, 98, 54, xlim=(-0.6, 1.6), xticks=(0, 1))
        axes.set_xticklabels([load for _, load in LOADS])
        late_jobs(axes)
        limit(axes, height(most))
        for i, (setup, look) in enumerate((("time-sharing", BASELINE), ("redirect-only", REDIRECT), ("q20", FULL)) if rows else ()):
            late = [[height(float(row[metric])) for row in rows if (row["load"], row["setup"]) == (load, setup)] for load, _ in LOADS]
            middles = [x + 0.225 * (i - 1) for x in (0, 1)]
            bars(axes, look, middles, 0.2, [max(values) for values in late])
            for middle, values in zip(middles, late):
                xs = [middle + 0.024 * (j - (len(values) - 1) / 2) for j in range(len(values))]
                axes.scatter(xs, values, s=1.6, facecolor="white", edgecolor=INK, linewidth=0.3, zorder=4, clip_on=False)
        if not rows:
            empty(axes)
    return plot.figure


def quota_for_deadlines(results):
    rows = by(read_csv(results / "vr-rtx4090/derived/each_setup.csv"), "load", "setup")
    plot = Plot(99)
    plot.stroke(66, 94, GRAPHICS, "Rendering")
    plot.stroke(140, 94, CUDA, "Perception")
    plot.text(4, 46, "Late jobs (%)", rotation=90)
    plot.text(132, 4, "Compute quota $q$ (TPCs)")
    quotas = BALANCED["RTX 4090"]
    for k, (load, title) in enumerate(LOADS):
        plot.title(75 + 112 * k, 83, "ab"[k], title)
        axes = plot.panel(26 + 112 * k, 21, 98, 55, xlim=(5, 57), xticks=quotas)
        late_jobs(axes)
        of_load = [rows[load, f"q{quota}"] for quota in quotas] if rows else []
        for quota, row in zip(quotas, of_load):
            if row["runs_in_time"] == row["runs"]:
                axes.axvspan(quota - 1, quota + 1, color=GREEN, alpha=0.18, linewidth=0)
        for (metric, _, most, color), style in zip(TASKS, (GRAPHICS, CUDA)):
            limit(axes, height(most), color, (0, (1, 1)))
            if of_load:
                line(axes, style, quotas, *[[height(value) for value in values] for values in ends(of_load, metric)])
        if not rows:
            empty(axes)
    return plot.figure


@dataclass(frozen=True)
class PaperFigure:
    number: int
    title: str
    draw: Callable
    data: tuple  # the files that it shows
    shows: str


FIGURES = (
    PaperFigure(10, "Scheduling ablation", ablation, ("micro-rtx4090/derived/each_setup.csv",),
                "Time sharing leaves CUDA 8%. Sharing one context gives it more, and the quota decides how much."),
    PaperFigure(11, "Throughput versus compute allocation", quota_sensitivity, ("micro-rtx4090/derived/each_setup.csv",),
                "CUDA's speed follows its quota in both scenes. Graphics falls in steps, and balanced quotas are at their ends."),
    PaperFigure(12, "Frame times when the quota or the mode changes", transitions, ("micro-rtx4090/derived/traces.csv",),
                "A change takes effect within about one frame."),
    PaperFigure(13, "Simulation throughput", simulation, ("simulation-rtx4090/derived/each_setup.csv", "simulation-a800/derived/each_setup.csv"),
                "Redirection makes every scene faster, and a small quota adds to that."),
    PaperFigure(14, "Driving-perception latency", driving, ("driving-orin/raw/times-heavy.csv",),
                "Only with a quota do all inferences stay within the budget of 33.33 ms."),
    PaperFigure(15, "AI gaming", gaming, ("gaming-rtx4090/derived/each_setup.csv", "gaming-a800/derived/each_setup.csv"),
                "Only with a quota are all frames in time. The language model gets slower for that."),
    PaperFigure(16, "VR deadline misses", deadlines, ("vr-rtx4090/derived/each_run.csv",),
                "With 20 TPCs for CUDA, both tasks are in time in all eight runs."),
    PaperFigure(17, "VR quota sensitivity", quota_for_deadlines, ("vr-rtx4090/derived/each_setup.csv",),
                "Of the balanced quotas, only 20 TPCs let both tasks be in time in every run."),
)


def save(results, folder):
    """Draws the figures as figure-10.pdf and so on, and as PNG files for the report. Leaves out those whose experiment has
    not run, or is not complete."""
    folder.mkdir(parents=True, exist_ok=True)
    for each in FIGURES:
        files = {kind: folder / f"figure-{each.number}.{kind}" for kind in ("pdf", "png")}
        for file in files.values():
            file.unlink(missing_ok=True)
        if not any((results / data).exists() for data in each.data):
            continue
        try:
            picture = each.draw(results)
        except (LookupError, ValueError, StopIteration):  # A setup is missing.
            continue
        picture.savefig(files["pdf"], metadata={"CreationDate": None})
        picture.savefig(files["png"], dpi=300)
