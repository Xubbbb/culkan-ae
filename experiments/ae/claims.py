"""Every number that section 7 of the paper prints, and how it follows from the tables of the experiments.

The results in results/ have to give exactly these numbers. New measurements give similar ones, so each number also says
how far off they may be.
"""
import statistics
from dataclasses import dataclass
from pathlib import Path

from . import driving, gaming, gaming_a800, gaming_quotas_a800, micro, simulation, simulation_a800, vr
from .tables import read_csv

# These quotas leave the same number of TPCs for graphics in each GPC. The paper only uses such quotas, except in the sweep
# of figure 11.
BALANCED = {"RTX 4090": (9, 20, 31, 42, 53), "A800": (5, 12, 19, 26, 33, 40, 47), "Orin": (2, 4, 6)}


@dataclass(frozen=True)
class Claim:
    sentence: str  # in the paper
    what: str
    paper: float  # as printed
    digits: int  # after the point
    value: float | None  # from the measurements, if there are any
    allowed: float  # difference between a new measurement and the paper
    files: tuple  # with the measurements

    def is_as_printed(self):
        return self.value is not None and abs(self.value - self.paper) <= 0.5 * 10**-self.digits + 1e-9

    def is_reproduced(self):
        return self.value is not None and abs(self.value - self.paper) <= self.allowed + 1e-9


class Results:
    """A folder with results, such as results/"""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.claims = []
        self.sentence = ""
        self.files = []

    def rows(self, experiment, table="derived/each_setup"):
        """Raises a KeyError if there are none."""
        file = f"{experiment.FOLDER}/{table}.csv"
        self.files.append(file)
        return read_csv(self.folder / file) or {}[file]

    def value(self, experiment, *setup, metric):
        """What came out for this setup. `metric` can end with _min or _max."""
        for row in self.rows(experiment):
            if tuple(row[key] for key in experiment.KEYS) == setup:
                return float(row[metric])
        raise KeyError(setup)

    def says(self, sentence):
        """The numbers that follow are in this sentence of the paper."""
        self.sentence = sentence

    def claim(self, what, paper, digits, value, allowed=None):
        """`value` is a function. It raises a KeyError if something it needs has not been measured. By default, new
        measurements may be 10% off, or one unit of the last printed digit."""
        self.files = []
        try:
            measured = float(value())
        except (KeyError, ValueError):  # A setup is missing, or all of its runs are.
            measured = None
        allowed = max(0.1 * abs(paper), 10**-digits) if allowed is None else allowed
        self.claims.append(Claim(self.sentence, what, paper, digits, measured, allowed, tuple(dict.fromkeys(self.files))))


def micro_claims(results: Results):
    def of(scene, setup, metric):
        return results.value(micro, scene, setup, metric=metric)

    results.says("A frame takes approximately 25 ms alone.")
    for scene in micro.SCENES:
        results.claim(f"{scene}: frame, ms", 25, 0, lambda: statistics.median(
            float(row["gfx_solo_ms"]) for row in results.rows(micro, "raw/summary") if row["tag"].startswith(f"sweep/{scene}/")))
    results.says("Default time sharing preserves 92% of standalone graphics throughput but leaves CUDA with only 8%.")
    for scene in micro.SCENES:
        results.claim(f"{scene}: graphics, %", 92, 0, lambda: of(scene, "time-sharing", "graphics_pct"))
        results.claim(f"{scene}: CUDA, %", 8, 0, lambda: of(scene, "time-sharing", "cuda_pct"))
    results.says("Redirect-only increases CUDA throughput by 4.9x for the vertex-bound scene and 3.5x for the fragment-bound scene, "
                 "while graphics throughput falls to 56% and 71%, respectively.")
    for scene, gain, graphics in (("vertex", 4.9, 56), ("fragment", 3.5, 71)):
        results.claim(f"{scene}: CUDA, times time sharing", gain, 1,
                      lambda: of(scene, "redirect-only", "cuda_pct") / of(scene, "time-sharing", "cuda_pct"))
        results.claim(f"{scene}: graphics, %", graphics, 0, lambda: of(scene, "redirect-only", "graphics_pct"))
    results.says("Relative to redirect-only, q=9 raises graphics throughput to 64% and 77% of solo in the two scenes, respectively.")
    for scene, graphics in (("vertex", 64), ("fragment", 77)):
        results.claim(f"{scene}: graphics, %", graphics, 0, lambda: of(scene, "q9", "graphics_pct"))
    results.says("The larger quota, q=42, favors CUDA, which reaches 67% of solo in both scenes.")
    for scene in micro.SCENES:
        results.claim(f"{scene}: CUDA, %", 67, 0, lambda: of(scene, "q42", "cuda_pct"))
    results.says("Hardware checks observe the requested allocation in every run.")
    results.claim("runs with a quota in which the GPU had another allocation, or that failed", 0, 0, lambda: sum(
        bool(run["problem"]) for run in results.rows(micro, "raw/runs") if run["setup"].startswith("q")), allowed=0)
    results.says("Compute throughput rises from 5% and 7% to 87% of its solo rate in the two scenes.")
    for scene, least in (("vertex", 5), ("fragment", 7)):
        results.claim(f"{scene}, q=1: CUDA, %", least, 0, lambda: of(scene, "q1", "cuda_pct"))
        results.claim(f"{scene}, q=53: CUDA, %", 87, 0, lambda: of(scene, "q53", "cuda_pct"))
    results.says("q=20 yields nearly the same graphics throughput as q=15 (64% and 63% of solo) with five more TPCs for CUDA.")
    for quota, graphics in ((20, 64), (15, 63)):
        results.claim(f"fragment, q={quota}: graphics, %", graphics, 0, lambda: of("fragment", f"q{quota}", "graphics_pct"))
    results.says("Across quotas, the median sum of normalized rates spans 0.60-1.04 and 0.86-1.03, respectively.")
    for scene, ends in (("vertex", (0.60, 1.04)), ("fragment", (0.86, 1.03))):
        for name, end, both in zip(("least", "most"), (min, max), ends):
            results.claim(f"{scene}: {name}", both, 2, lambda: end(of(scene, f"q{quota}", "both_pct") for quota in micro.QUOTAS) / 100)

    def cost(scene, column):
        return {row["scene"]: float(row[column]) for row in results.rows(micro, "derived/cost_of_a_call")}[scene]
    results.says("The median per-run mean host cost of asynchronous control is 1.0 us. Control commands add no measurable GPU time to a "
                 "frame. With CUDA active, the host cost rises to 5.3-5.4 us.")
    results.claim("without CUDA, us", 1.0, 1, lambda: cost("no CUDA", "call_us"), allowed=1)
    results.claim("without CUDA: a frame gets longer by, us", 0, 0, lambda: cost("no CUDA", "frame_us"), allowed=5)
    for scene, call in (("fragment", 5.3), ("vertex", 5.4)):
        results.claim(f"next to CUDA, {scene}, us", call, 1, lambda: cost(scene, "call_us"), allowed=5)

    def reactions():
        return [int(row["isolated_after_ms"]) for row in results.rows(micro, "derived/reactions")]
    results.says("A changed quota is fully in force 16-42 ms after the request.")
    results.claim("least, ms", 16, 0, lambda: min(reactions()), allowed=16)
    results.claim("most, ms", 42, 0, lambda: max(reactions()), allowed=42)

    def frames(scene, change, **wanted):
        times = [float(row["gpu_ms"]) for row in results.rows(micro, "derived/traces")
                 if (row["scene"], row["change"]) == (scene, change) and wanted.items() <= row.items()]
        return times or {}["no traces"]
    results.says("Alternating between q=9 and q=42 produces recurring frame-time plateaus near 31.7 and 73.9 ms for the fragment-bound scene.")
    for quota, plateau in ((9, 31.7), (42, 73.9)):
        results.claim(f"q={quota}: median frame, ms", plateau, 1, lambda: statistics.median(frames("fragment", "quota", quota=str(quota))))
    results.says("The vertex-bound scene exhibits large fluctuations, reaching 122 ms, while mode changes take effect within one frame.")
    results.claim("vertex: longest frame, ms", 122, 0, lambda: max(frames("vertex", "quota")), allowed=61)
    results.claim("fragment: first frames after a mode change that are more than 5% off", 0, 0, lambda: sum(
        abs(time / statistics.median(frames("fragment", "mode", mode=mode)) - 1) > 0.05
        for mode in ("inter-sm", "intra-sm") for time in frames("fragment", "mode", mode=mode, after_change="1")))


def simulation_claims(results: Results):
    both = (("RTX 4090", simulation, 9), ("A800", simulation_a800, 5))

    def among_scenes(end, experiment, setup, metric="speedup"):
        return end(results.value(experiment, scene, setup, metric=metric) for scene in simulation.ROBOTS)

    def least_and_most(setups, ranges):
        for (gpu, experiment, _), setup, ends in zip(both, setups, ranges):
            for name, end, speedup in zip(("least", "most"), (min, max), ends):
                results.claim(f"{gpu}: {name}, times time sharing", speedup, 2, lambda: among_scenes(end, experiment, setup), 0.05 * speedup)

    results.says("Culkan-full uses q=9 on RTX 4090 and q=5 on A800. (These are the balanced quotas with the highest mean speedup.)")
    for gpu, experiment, quota in both:
        results.claim(f"{gpu}: best balanced quota", quota, 0, lambda: max(
            (each for each in experiment.QUOTAS if each in BALANCED[gpu]), key=lambda each: statistics.geometric_mean(
                results.value(experiment, scene, f"q{each}", metric="speedup") for scene in simulation.ROBOTS)), allowed=0)
    results.says("Redirection raises throughput by 1.39-1.57x on RTX 4090 and 1.50-1.60x on A800.")
    least_and_most(("redirect-only", "redirect-only"), ((1.39, 1.57), (1.50, 1.60)))
    results.says("Partitioning increases these gains to 1.44-1.61x and 1.59-1.64x.")
    least_and_most(("q9", "q5"), ((1.44, 1.61), (1.59, 1.64)))
    results.says("Peak throughput reaches 22.6 and 11.0 thousand steps/s, respectively.")
    for (gpu, experiment, quota), peak in zip(both, (22.6, 11.0)):
        results.claim(f"{gpu}: thousand steps/s", peak, 1, lambda: among_scenes(max, experiment, f"q{quota}", "steps_per_s") / 1000)
    results.says("Gains persist across all four scenes.")
    for gpu, experiment, quota in both:
        for what, setup in (("redirection", "redirect-only"), ("and partitioning", f"q{quota}")):
            results.claim(f"{gpu}, {what}: scenes that are faster than with time sharing", 4, 0, lambda: sum(
                results.value(experiment, scene, setup, metric="speedup") > 1 for scene in simulation.ROBOTS), allowed=0)


def driving_claims(results: Results):
    def of(load, setup, metric):
        return results.value(driving, load, setup, metric=metric)

    def of_all_images(load, setup, column):
        images = {(row["load"], row["setup"]): row for row in results.rows(driving, "derived/all_images")}
        return float(images[load, setup][column])

    tuned = "time-sharing-4ms"
    results.says("From seven priority/time-slice settings, we select the lowest p99 inference latency subject to preserving 60 FPS: a 4-ms "
                 "compute time slice. Culkan-full uses four of eight TPCs for compute, selected from quotas q in {2,4,6}.")
    results.claim("is a 4-ms slice the best way to share the time? (1: yes)", 1, 0, lambda: {
        row["load"]: row["way"] for row in results.rows(driving) if row["setup"] == "best-time-sharing"}["heavy"] == tuned, allowed=0)
    results.claim("largest balanced quota that renders in time", 4, 0, lambda: max(
        quota for quota in BALANCED["Orin"] if of("heavy", f"q{quota}", "late_frames_pct_max") <= driving.MOST_LATE), allowed=0)
    results.says("All four configurations sustain 60 FPS in every run.")
    for setup in ("time-sharing", tuned, "redirect-only", "q4"):
        results.claim(f"{setup}: fewest frames/s", 60, 0, lambda: of("heavy", setup, "frames_per_s_min"), allowed=1)
    results.says("Baseline and tuned time sharing miss the inference budget for 99.9% and 100% of samples, respectively; redirect-only "
                 "misses it for 64.8%.")
    for setup, late in (("time-sharing", 99.9), (tuned, 100), ("redirect-only", 64.8)):
        results.claim(f"{setup}: late inferences, %", late, 1, lambda: of_all_images("heavy", setup, "late_images_pct"), allowed=10)
    results.says("With partitioning, all 1,986 measured inferences finish within the budget: pooled p99 is 30.13 ms and the maximum is 30.19 ms.")
    results.claim("inferences", 1986, 0, lambda: of_all_images("heavy", "q4", "images"))
    results.claim("late inferences", 0, 0, lambda: of_all_images("heavy", "q4", "late_images"), allowed=20)
    results.claim("p99, ms", 30.13, 2, lambda: of_all_images("heavy", "q4", "image_ms_p99"))
    results.claim("maximum, ms", 30.19, 2, lambda: of_all_images("heavy", "q4", "image_ms_max"), allowed=12)
    results.says("At the lightest 60-Hz rendering load, baseline already meets the budget; at the intermediate one, redirect-only does at p99.")
    results.claim("lightest: late inferences of the baseline, %", 0, 0, lambda: of_all_images("light", "time-sharing", "late_images_pct"))
    results.claim("intermediate: late inferences of the baseline, % (too many)", 77, 0, lambda: of_all_images("medium", "time-sharing", "late_images_pct"))
    results.claim("intermediate: p99 of redirect-only, ms (below 33.33)", 32.8, 1, lambda: of_all_images("medium", "redirect-only", "image_ms_p99"), 0.4)

    loads = [f"without-beat-{rounds}" for rounds in driving.LOADS_WITHOUT_BEAT]
    results.says("Across four shader loads with unpaced rendering, q=4 lowers median inference latency by 27.4-68.7% while retaining "
                 "65.1-107.4% of baseline frame rate, and keeps every inference within 33.33 ms.")

    def compared(metric):
        return [100 * of(load, "q4", metric) / of(load, "time-sharing", metric) for load in loads]
    results.claim("least reduction, %", 27.4, 1, lambda: 100 - max(compared("image_ms_p50")), allowed=5)
    results.claim("most reduction, %", 68.7, 1, lambda: 100 - min(compared("image_ms_p50")))
    results.claim("fewest frames kept, %", 65.1, 1, lambda: min(compared("frames_per_s")))
    results.claim("most frames kept, %", 107.4, 1, lambda: max(compared("frames_per_s")))
    results.claim("late inferences, %", 0, 0, lambda: max(of(load, "q4", "late_images_pct_max") for load in loads))
    results.says("Partitioning without redirection (q=6) leaves median latency near baseline (60.5 ms); combining them lowers it to 23.1 ms.")
    for what, setup, latency in (("baseline", "time-sharing", 60.5), ("partitioning without redirection", "quota-without-sharing", 60.5),
                                 ("both", "q6", 23.1)):
        results.claim(f"{what}: median, ms", latency, 1, lambda: of("without-beat-8000", setup, "image_ms_p50"))


def gaming_claims(results: Results):
    small, large = gaming.MODELS, gaming_a800.MODELS

    def of(workload, model, setup, metric):
        return results.value(gaming, workload, model, setup, metric=metric)

    def on_a800(model, setup, metric):
        return results.value(gaming_a800, model, setup, metric=metric)

    def kept(workload):
        return [100 * of(workload, model, "q9", "tokens_per_s") / of(workload, model, "time-sharing", "tokens_per_s") for model in small]

    def kept_on_a800():
        return [100 * on_a800(model, "q12", "tokens_per_s") / on_a800(model, "time-sharing", "tokens_per_s") for model in large]

    results.says("The A800's 300-W limit lowers its clock to about 1.32 GHz during inference (table 3).")
    results.claim("clock of the SMs, GHz", 1.32, 2, lambda: statistics.mean(
        float(row["sm_clock_mhz"]) for row in results.rows(gaming_a800, "raw/seen-by-gpu")) / 1000)
    results.says("Quota sweeps select these settings to meet the graphics budget while retaining inference throughput. (q=9 on RTX 4090 and "
                 "q=12 on A800 are the largest balanced quotas that do.)")
    results.claim("RTX 4090: largest balanced quota with 99% of the frames in time", 9, 0, lambda: max(
        quota for quota in BALANCED["RTX 4090"] if quota <= max(gaming.OTHER_QUOTAS)
        and all(of("demanding", model, f"q{quota}", "frames_in_time_pct_min") >= 99 for model in small)), allowed=0)
    results.claim("A800: largest balanced quota with 99% of the frames rendered", 12, 0, lambda: max(
        quota for quota in BALANCED["A800"] if quota in gaming_quotas_a800.QUOTAS
        and results.value(gaming_quotas_a800, "7B fp16", f"q{quota}", metric="frames_rendered_pct_min") >= 99), allowed=0)
    results.says("We report demanding graphics settings where rendering alone consumes 67-78% of the 16.67-ms frame budget.")
    for name, end, share in (("least", min, 67), ("most", max, 78)):
        results.claim(f"RTX 4090: {name}, %", share, 0, lambda: end(
            100 * of("demanding", model, "alone", "frame_ms_p50") / gaming.BUDGET_MS for model in small))
    results.claim("A800, %", 74, 0, lambda: 100 * on_a800("none", "graphics-alone", "latency_ms_p50") / gaming.BUDGET_MS)
    results.says("Redirection improves graphics performance on both GPUs, but its p99 remains above the frame budget at these loads.")
    results.claim("RTX 4090: lowest p99, ms", 17.0, 1, lambda: min(of("demanding", model, "redirect-only", "frame_ms_p99") for model in small), 0.3)
    results.claim("A800: lowest p99, ms", 19.3, 1, lambda: min(on_a800(model, "redirect-only", "latency_ms_p99") for model in large), 2.5)
    results.says("Partitioning lowers GPU-time p99 to 13.43-15.83 ms on RTX 4090 and completion-latency p99 to 15.05-15.10 ms on A800.")
    for name, end, p99, p99_on_a800 in (("lowest", min, 13.43, 15.05), ("highest", max, 15.83, 15.10)):
        results.claim(f"RTX 4090: {name}, ms", p99, 2, lambda: end(of("demanding", model, "q9", "frame_ms_p99") for model in small), 0.8)
        results.claim(f"A800: {name}, ms", p99_on_a800, 2, lambda: end(on_a800(model, "q12", "latency_ms_p99") for model in large))
    results.says("Every RTX 4090 frame at these loads stays within the GPU budget, and A800 drops no frames with partitioning.")
    results.claim("RTX 4090: fewest frames in time, %", 100, 2, lambda: min(of("demanding", model, "q9", "frames_in_time_pct_min") for model in small), 1)
    results.claim("A800: fewest frames rendered, %", 100, 2, lambda: min(on_a800(model, "q12", "frames_rendered_pct_min") for model in large), 1)
    results.says("Culkan-full retains 42-63% of baseline prefill throughput across these four configurations.")
    results.claim("RTX 4090: least, %", 42, 0, lambda: min(kept("demanding")))
    results.claim("RTX 4090: most, %", 63, 0, lambda: max(kept("demanding")))
    results.claim("A800: least, %", 55, 0, lambda: min(kept_on_a800()))
    results.claim("A800: most, %", 61, 0, lambda: max(kept_on_a800()))
    results.says("In a lighter RTX 4090 experiment, where solo rendering uses 45% of the frame budget, redirect-only already stays within the "
                 "GPU budget; partitioning further reduces GPU-time p99 to at most 9.1 ms while retaining 91-99% of baseline prefill throughput.")
    results.claim("rendering alone, %", 45, 0, lambda: 100 * of("lighter", "Qwen2.5-7B", "alone", "frame_ms_p50") / gaming.BUDGET_MS)
    results.claim("redirect-only: highest p99, ms (below 16.67)", 12.0, 1, lambda: max(of("lighter", model, "redirect-only", "frame_ms_p99") for model in small))
    results.claim("highest p99, ms", 9.1, 1, lambda: max(of("lighter", model, "q9", "frame_ms_p99") for model in small))
    results.claim("tokens/s: least, %", 91, 0, lambda: min(kept("lighter")))
    results.claim("tokens/s: most, %", 99, 0, lambda: max(kept("lighter")))


def vr_claims(results: Results):
    nominal, heavy, too_heavy = "6.4 ms", "7.2 ms", "8.1 ms"

    def of(load, setup, metric="runs_in_time"):
        return results.value(vr, load, setup, metric=metric)

    def runs(load, setup, number):
        results.claim(f"{load}, {setup}: runs that meet both SLOs, of 8", number, 0, lambda: of(load, setup))

    results.says("Solo rendering takes 5.6 ms; nominal and heavy perception take 6.4 and 7.2 ms.")
    results.claim("rendering, ms", 5.6, 1, lambda: of(nominal, "time-sharing", "frame_ms_alone"))
    for load, alone in ((nominal, 6.4), (heavy, 7.2)):
        results.claim("perception, ms", alone, 1, lambda: of(load, "time-sharing", "perception_ms_alone"))
    results.says("At nominal load, time sharing misses up to a third of rendering deadlines; redirect-only meets both SLOs in seven of eight runs.")
    results.claim("time sharing: most late frames, %", 33, 0, lambda: of(nominal, "time-sharing", "late_frames_pct_max"), 10)
    runs(nominal, "redirect-only", 7)
    results.says("Under heavy load, they meet both SLOs in only two and five runs, respectively, and up to half of the perception jobs are late.")
    runs(heavy, "time-sharing", 2)
    runs(heavy, "redirect-only", 5)
    results.claim("most late perception jobs, %", 50, 0, lambda: max(
        of(heavy, setup, "late_perception_pct_max") for setup in ("time-sharing", "redirect-only")))
    results.says("With q=20, Culkan-full meets both SLOs in every run: under heavy load, rendering misses are zero and perception misses have a "
                 "median of 0.10% (0-1.46% across runs). Median per-run p99 latencies are 8.75 and 16.28 ms, respectively.")
    runs(nominal, "q20", 8)
    runs(heavy, "q20", 8)
    results.claim("most late frames, %", 0, 0, lambda: of(heavy, "q20", "late_frames_pct_max"))
    for end, name, late in (("", "median", 0.10), ("_min", "least", 0), ("_max", "most", 1.46)):
        results.claim(f"late perception jobs: {name}, %", late, 2, lambda: of(heavy, "q20", "late_perception_pct" + end), allowed=5 - late)
    results.claim("p99 of the frames, ms", 8.75, 2, lambda: of(heavy, "q20", "frame_ms_p99"))
    results.claim("p99 of the perception, ms", 16.28, 2, lambda: of(heavy, "q20", "perception_ms_p99"))
    results.says("No tested heavy-load setting meets a stricter 1% limit for both tasks.")
    results.claim("setups in which at most 1% of both are late in every run", 0, 0, lambda: sum(
        max(float(row["late_frames_pct_max"]), float(row["late_perception_pct_max"])) <= 1
        for row in results.rows(vr) if row["load"] == heavy), allowed=0)
    results.says("Of the balanced quotas, only q=20 meets both SLOs in every run. q=9 protects rendering but violates the perception SLO in one run "
                 "under nominal load and five under heavy load; larger quotas violate the rendering SLO.")
    results.claim("balanced quotas that meet both SLOs in every run", 1, 0, lambda: sum(
        all(of(load, f"q{quota}") == len(vr.SHIFTS) for load in (nominal, heavy)) for quota in vr.BALANCED))
    results.claim("q=9: most late frames, %", 0, 0, lambda: max(of(load, "q9", "late_frames_pct_max") for load in (nominal, heavy)))
    runs(nominal, "q9", 7)
    runs(heavy, "q9", 3)
    results.claim("larger ones: fewest late frames, % (more than 1)", 100, 0, lambda: min(
        of(load, f"q{quota}", "late_frames_pct_min") for load in (nominal, heavy) for quota in vr.BALANCED if quota > 20))
    results.says("q=20 meets both limits across solo perception latencies of 4.7-7.2 ms, but not at 8.1 ms, where the two tasks need 99% of the GPU.")
    results.claim("loads at which every run meets both SLOs, of 5", 4, 0, lambda: sum(of(load, "q20") == len(vr.SHIFTS) for load in vr.LOADS))
    results.claim("lowest load, ms", 4.7, 1, lambda: of("4.6 ms", "time-sharing", "perception_ms_alone"))
    results.claim("highest load, ms", 8.1, 1, lambda: of(too_heavy, "time-sharing", "perception_ms_alone"))
    runs(too_heavy, "q20", 0)
    results.claim("both tasks need so much of the GPU, %", 99, 0, lambda: (
        90 * of(too_heavy, "time-sharing", "frame_ms_alone") + 60 * of(too_heavy, "time-sharing", "perception_ms_alone")) / 10)


SECTIONS = {"7.2 Microbenchmarks": micro_claims, "7.3 Throughput: Embodied AI Simulation": simulation_claims,
            "7.4 Compute SLO: Driving Perception": driving_claims, "7.5 Graphics SLO: AI Gaming": gaming_claims,
            "7.6 Dual SLOs: VR Rendering and Perception": vr_claims}


def all_claims(folder):
    """The claims of each section, with the values from this folder"""
    sections = {}
    for title, add_claims in SECTIONS.items():
        results = Results(folder)
        add_claims(results)
        sections[title] = results.claims
    return sections
