"""Section 7.4: does a neural network see each image in time while the GPU also renders? On a Jetson AGX Orin."""
from . import places, tables
from .setups import REDIRECT_ONLY, TIME_SHARING, with_one_sided_quota, with_quota
from .tables import Metric, measurements, write_csv

FOLDER = "driving-orin"
MINUTES = 87
SETUP = "setup/driving.sh"
KEYS = ("load", "setup")
METRICS = {
    "late_images_pct": Metric("late images, %", False, 2, in_points=True),
    "image_ms_p50": Metric("half of the images within, ms", False, 2),
    "image_ms_p99": Metric("99% of the images within, ms", False, 2),
    "image_ms_max": Metric("all images within, ms", False, 2),
    "late_frames_pct": Metric("late frames, %", False, 2, in_points=True),
    "frame_ms_p99": Metric("99% of the frames within, ms", False, 2),
    "frames_per_s": Metric("frames/s", True, 2),
    "image_ms_alone": Metric("half of the images within, alone, ms", False, 2),
    "frame_ms_alone": Metric("half of the frames within, alone, ms", False, 2),
}
REPETITIONS, REPETITIONS_WITHOUT_BEAT = 3, 2

# An image has to be seen within 33.3 ms, and a frame has to be done before the next one is due. Up to 1% can be late.
BUDGET_MS = 33.33
MOST_LATE = 1  # in percent

# How much work a frame is: rounds of the loop in the shader. It takes 4.2, 6.7 and 8.0 ms alone. The network needs 20 ms
# for an image.
LOADS = {"light": 4000, "medium": 6600, "heavy": 8000}
LOADS_WITHOUT_BEAT = (2000, 4000, 8000, 16000)

QUOTAS = (2, 3, 4, 5, 6)  # 4 is the largest one with which the frames are in time.

# Without Culkan, one can still give CUDA more turns or longer ones. We try all of these, and compare with the best.
TURNS = {
    "high-medium": ["--cuda-priority", "high", "--graphics-priority", "medium"],
    "high-high": ["--cuda-priority", "high", "--graphics-priority", "high"],
    **{f"{ms}ms": ["--cuda-time-slice-us", 1000 * ms] for ms in (3, 4, 5, 6, 8)},
}


def missing():
    return "" if places.NETWORK.exists() else f"There is no network in {places.NETWORK}. {SETUP} prepares it"


def run(campaign):
    def measure(name, setup, rounds, *options, **how):
        campaign.run(name, setup, [campaign.programs / "culkan_driving", "--network", places.NETWORK, "--rounds", rounds,
                                   "--tag", name, "--summary", campaign.raw / "summary.csv", *options], **how)

    # Culkan's own default without a quota is inter-SM mode. The other one is slow for CUDA on this GPU.
    setups = [("time-sharing", TIME_SHARING, [])]
    setups += [(f"time-sharing-{turns}", TIME_SHARING, options) for turns, options in TURNS.items()]
    setups += [("redirect-only", REDIRECT_ONLY, []), ("intra-sm", REDIRECT_ONLY, ["--mode", "intra-sm"])]
    setups += [(setup.name, setup, []) for setup in (with_one_sided_quota(4), *map(with_quota, QUOTAS))]
    for repetition in range(1, REPETITIONS + 1):
        for load, rounds in LOADS.items():
            for name, setup, options in setups:
                measure(f"{load}/{name}/{repetition}", setup, rounds, *options, "--times", campaign.raw / f"times-{load}.csv")

    # Which TPCs does the GPU give to CUDA without a quota? NVIDIA's driver decides that.
    measure(f"look/{REDIRECT_ONLY.name}/1", REDIRECT_ONLY, LOADS["medium"], watch_after=12)

    # If the renderer does not wait for the next beat, how many frames does the network cost?
    without_beat = ["--frame-rate", 0]
    for repetition in range(1, REPETITIONS_WITHOUT_BEAT + 1):
        for rounds in LOADS_WITHOUT_BEAT:
            for setup in (TIME_SHARING, with_one_sided_quota(6), *map(with_quota, (2, 4, 6))):
                measure(f"without-beat-{rounds}/{setup.name}/{repetition}", setup, rounds, *without_beat)
        # What is a quota worth if CUDA stays in a context of its own?
        measure(f"without-beat-8000/quota-without-sharing/{repetition}", TIME_SHARING, 8000, *without_beat,
                environment=campaign.culkan.environment(with_one_sided_quota(6)) | {"CULKAN_SHARE": "0"})


def renders_in_time(run):
    return float(run["late_frames_pct"]) <= MOST_LATE


def make_tables(folder):
    runs = []
    for row in measurements(folder, "summary.csv"):
        load, setup, repetition = row["tag"].split("/")
        if load == "look":
            continue
        runs.append({"load": load, "setup": setup, "repetition": repetition,
                     "late_images_pct": 100 * float(row["comp_miss_rate"]),
                     **{f"image_ms_{which}": float(row[f"comp_{which}"]) for which in ("p50", "p99", "max")},
                     "late_frames_pct": 100 * float(row["gfx_miss_rate"]), "frame_ms_p99": float(row["gfx_p99"]),
                     "frames_per_s": float(row["frames_per_s"]),
                     "image_ms_alone": float(row["comp_solo_p50"]), "frame_ms_alone": float(row["gfx_solo_p50"])})
    table = tables.write(folder, runs, KEYS, METRICS,
                         in_time=lambda run: renders_in_time(run) and run["late_images_pct"] <= MOST_LATE)

    # Which way to share the time is the best one that still renders in time? If two of them are late about equally often,
    # the one with the faster images is better.
    for load in LOADS:
        ways = [row for row in table if row["load"] == load and row["setup"].startswith("time-sharing") and renders_in_time(row)]
        if ways:
            best = min(ways, key=lambda row: (round(float(row["late_images_pct"])), float(row["image_ms_p99"])))
            table.append(best | {"setup": "best-time-sharing", "way": best["setup"]})
    write_csv(folder / "derived/each_setup.csv", [{"load": "", "setup": "", "way": ""} | row for row in table])

    # The images of all runs together, as in the figure
    pooled = []
    for load in LOADS:
        images = {}
        for row in measurements(folder, f"times-{load}.csv"):
            if row["task"] == "perception":
                images.setdefault(row["tag"].split("/")[1], []).append(float(row["latency_ms"]))
        for setup, times in images.items():
            late = sum(time > BUDGET_MS for time in times)
            pooled.append({"load": load, "setup": setup, "images": len(times), "late_images": late,
                           "late_images_pct": f"{100 * late / len(times):.4f}",
                           "image_ms_p99": f"{tables.percentile(times, 0.99):.4f}", "image_ms_max": f"{max(times):.4f}"})
    write_csv(folder / "derived/all_images.csv", pooled)
