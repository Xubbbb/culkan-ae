"""Section 7.6: a VR headset renders and tracks its user. Do both tasks meet their deadlines?

A frame is due every 11.1 ms, and a perception job every 16.7 ms. Both are multiples of 5.6 ms, so the shift between the
two beats is a time from 0 to 5.6 ms. It stays the same for a whole run, and it decides which work meets on the GPU. If
one leaves it to chance, it is what the last frame of the warm-up leaves behind, and several runs of a setup get almost
the same. So here, each setup runs once with each of eight shifts.
"""
from . import tables
from .setups import REDIRECT_ONLY, TIME_SHARING, with_one_sided_quota, with_quota
from .tables import Metric, measurements

FOLDER = "vr-rtx4090"
MINUTES = 95
KEYS = ("load", "setup")
METRICS = {
    "late_frames_pct": Metric("late frames, %", False, 2, in_points=True),
    "late_perception_pct": Metric("late perception, %", False, 2, in_points=True),
    "frame_ms_p99": Metric("99% of the frames within, ms", False, 2),
    "perception_ms_p99": Metric("99% of the perception within, ms", False, 2),
    "frame_ms_alone": Metric("half of the frames within, alone, ms", False, 2),
    "perception_ms_alone": Metric("half of the perception within, alone, ms", False, 2),
}
SHIFTS = (0, 0.7, 1.4, 2.1, 2.8, 3.5, 4.2, 4.9)  # in ms

# How much work the perception has: so long takes a job alone, with so many rounds of the kernels' loop. With the last one,
# both tasks together need the whole GPU.
LOADS = {"4.6 ms": 8000, "6.4 ms": 11000, "6.9 ms": 12000, "7.2 ms": 12500, "8.1 ms": 14000}
BALANCED = (9, 20, 31, 42, 53)  # These leave the same number of TPCs in each GPC.
QUOTAS = tuple(sorted({4, 15, 26, *BALANCED}))
LOADS_FOR_ALL_QUOTAS = ("6.4 ms", "6.9 ms", "7.2 ms")
BEST = 20

MOST_LATE_FRAMES, MOST_LATE_JOBS = 1, 5  # in percent


def run(campaign):
    for shift in SHIFTS:
        for load, rounds in LOADS.items():
            quotas = QUOTAS if load in LOADS_FOR_ALL_QUOTAS else (BEST,)
            for setup in (TIME_SHARING, REDIRECT_ONLY, with_one_sided_quota(BEST), *map(with_quota, quotas)):
                name = f"{load}/{setup.name}/{shift}"
                campaign.run(name, setup, [campaign.programs / "culkan_vr", "--cuda-rounds", rounds, "--seconds", 8,
                                           "--shift-ms", shift, "--tag", name, "--summary", campaign.raw / "summary.csv"])
    for load, rounds in LOADS.items():
        name = f"look/{load}/{REDIRECT_ONLY.name}"
        campaign.run(name, REDIRECT_ONLY, [campaign.programs / "culkan_vr", "--cuda-rounds", rounds, "--tag", name],
                     watch_after=9)


def meets_both_limits(run):
    return run["late_frames_pct"] <= MOST_LATE_FRAMES and run["late_perception_pct"] <= MOST_LATE_JOBS


def make_tables(folder):
    runs = []
    for row in measurements(folder, "summary.csv"):
        load, setup, shift = row["tag"].split("/")
        runs.append({"load": load, "setup": setup, "repetition": shift,
                     "late_frames_pct": 100 * float(row["gfx_miss_rate"]),
                     "late_perception_pct": 100 * float(row["comp_miss_rate"]),
                     "frame_ms_p99": float(row["gfx_p99"]), "perception_ms_p99": float(row["comp_p99"]),
                     "frame_ms_alone": float(row["gfx_solo_p50"]), "perception_ms_alone": float(row["comp_solo_p50"])})
    tables.write(folder, runs, KEYS, METRICS, meets_both_limits)
