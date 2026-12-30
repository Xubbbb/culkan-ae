"""The basic test: do Culkan, the isolation and the measurements work on this GPU?

A renderer and a CUDA kernel run next to each other, first with time sharing and then with Culkan. This needs no other
software, and takes about a minute.
"""
from . import tables
from .setups import REDIRECT_ONLY, TIME_SHARING, with_quota
from .tables import Metric, measurements, read_csv

FOLDER = "quick"
KEYS = ("setup",)
METRICS = {
    "graphics_pct": Metric("graphics, % of its speed alone", True, 1),
    "cuda_pct": Metric("CUDA, % of its speed alone", True, 1),
}

# For each GPU: its TPCs, a balanced quota, and how much work the shader and the kernel have to do so that a frame takes
# about 25 ms and a kernel about 2.5 ms
GPUS = {"rtx4090": (64, 20, 160000, 60000), "a800": (54, 19, 90000, 34000), "orin": (8, 4, 12000, 4600)}


def run(campaign):
    _, quota, rounds, cuda_rounds = GPUS[campaign.card.folder]
    for setup in (TIME_SHARING, REDIRECT_ONLY, with_quota(quota)):
        campaign.run(setup.name, setup, [campaign.programs / "culkan_micro", "--rounds", rounds, "--cuda-rounds", cuda_rounds,
                                         "--tag", setup.name, "--summary", campaign.raw / "summary.csv"])


def make_tables(folder):
    tables.write(folder, [
        {"setup": row["tag"], "repetition": 1, "graphics_pct": 100 * float(row["gfx_norm"]), "cuda_pct": 100 * float(row["cuda_norm"])}
        for row in measurements(folder, "summary.csv")], KEYS, METRICS)


def verdict(folder, gpu):
    """Prints what came out, and returns whether it is as expected: with a quota, CUDA gets about its share of the TPCs."""
    tpcs, quota, *_ = GPUS[gpu]
    share = 100 * quota / tpcs
    speed = {row["setup"]: (float(row["graphics_pct"]), float(row["cuda_pct"])) for row in read_csv(folder / "derived/each_setup.csv")}
    if len(speed) < 3:
        print(f"\nNot all programs ran as they should. {folder}/raw/output.log has everything that they said.")
        return False
    print("\n                                   Vulkan     CUDA    (% of their speed alone)")
    for setup, what in (("time-sharing", "Time sharing"), ("redirect-only", "Culkan without a quota"),
                        (f"q{quota}", f"Culkan, {quota} of {tpcs} TPCs for CUDA")):
        print(f"  {what:<32} {speed[setup][0]:6.1f}   {speed[setup][1]:6.1f}")
    print(f"\n  With {quota} of {tpcs} TPCs, CUDA should get about {share:.0f}%, and more than with time sharing.")
    return abs(speed[f"q{quota}"][1] - share) <= 10 and speed[f"q{quota}"][1] > speed["time-sharing"][1]
