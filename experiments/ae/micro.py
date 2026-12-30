"""Section 7.2: how fast are a renderer and CUDA kernels next to each other, and what does a change cost?"""
from . import tables
from .setups import REDIRECT_ONLY, TIME_SHARING, with_one_sided_quota, with_quota
from .tables import Metric, measurements, write_csv

FOLDER = "micro-rtx4090"
MINUTES = 30
KEYS = ("scene", "setup")
METRICS = {
    "graphics_pct": Metric("graphics, % of its speed alone", True, 1),
    "cuda_pct": Metric("CUDA, % of its speed alone", True, 1),
    "both_pct": Metric("both together, %", True, 1),
    "frame_ms_p95": Metric("95% of the frames within, ms", False, 1),
}
COST = {"call_us": Metric("one call, us", False, 2), "frame_us": Metric("a frame is longer by, us", False, 1)}

SCENES = ("vertex", "fragment")
BALANCED = (9, 20, 31, 42, 53)  # These leave the same number of TPCs in each GPC.
QUOTAS = tuple(sorted({1, 4, 15, 26, 37, 48, *BALANCED}))
LOW, HIGH = 9, 42  # for the comparison with the other setups. There, we also show what isolation adds to a quota.
REPETITIONS = 5
REPETITIONS_OF_CHANGES = 3


def run(campaign):
    def measure(name, setup, scene, *options, **how):
        campaign.run(name, setup, [campaign.programs / "culkan_micro", "--scene", scene, "--tag", name,
                                   "--summary", campaign.raw / "summary.csv", *options], **how)

    setups = [TIME_SHARING, REDIRECT_ONLY, with_one_sided_quota(LOW), with_one_sided_quota(HIGH), *map(with_quota, QUOTAS)]
    for repetition in range(1, REPETITIONS + 1):
        for scene in SCENES:
            for setup in setups:  # one after another, so that slow changes of the machine affect all alike
                measure(f"sweep/{scene}/{setup.name}/{repetition}", setup, scene)

    # Which TPCs does the GPU give to CUDA without a quota? NVIDIA's driver decides that.
    for scene in SCENES:
        measure(f"look/{scene}/{REDIRECT_ONLY.name}", REDIRECT_ONLY, scene, "--frames", 160, watch_after=3.5)

    # Where does the graphics work run? Shaders and kernels write down on which SM they are. CUDA has to stay on its TPCs
    # between two frames, too, so that one can tell which ones these are.
    for scene in SCENES:
        for setup in (with_one_sided_quota(LOW), with_quota(LOW), with_one_sided_quota(HIGH), with_quota(HIGH)):
            name = f"where/{scene}/{setup.name}"
            campaign.run(name, setup, [campaign.programs / "culkan_where", "--scene", scene, "--tag", name,
                                       "--summary", campaign.raw / "where.csv"], environment={"CULKAN_CAP": "always"})

    # What does it cost to send the same quota again? Short frames without CUDA show it best, and then there is nothing
    # to isolate.
    again = ["--change-every", 2, "--change-to", 20]
    alone = ["--rounds", 400, "--cuda", 0, "--warmup", 30, "--frames", 400]
    for repetition in range(1, REPETITIONS_OF_CHANGES + 1):
        measure(f"cost/no CUDA/{repetition}", with_one_sided_quota(20), "vertex", *alone, *again)
        for scene in SCENES:
            measure(f"cost/{scene}/{repetition}", with_quota(20), scene, *again)

    # How do the frames react to a different quota or mode? In intra-SM mode, CUDA has no TPCs of its own that could be
    # isolated, so this starts from what NVIDIA's driver does by itself.
    for scene in SCENES:
        for kind, setup, change_to in (("quota", with_quota(LOW), f"{HIGH},{LOW}"), ("mode", REDIRECT_ONLY, "inter-sm,intra-sm")):
            measure(f"trace/{scene}/{kind}", setup, scene, "--frames", 150, "--change-every", 30,
                    "--change-to", change_to, "--frames-file", campaign.raw / "frames.csv", quota_changes=True)


def make_tables(folder):
    sweep, costs = [], []
    for row in measurements(folder, "summary.csv"):
        what, scene, *setup, repetition = row["tag"].split("/")
        if what == "sweep":
            sweep.append({"scene": scene, "setup": setup[0], "repetition": repetition,
                          "graphics_pct": 100 * float(row["gfx_norm"]), "cuda_pct": 100 * float(row["cuda_norm"]),
                          "both_pct": 100 * float(row["stp"]), "frame_ms_p95": float(row["gfx_corun_p95"])})
        if what == "cost":
            costs.append({"scene": scene, "call_us": float(row["call_us"]),
                          "frame_us": 1000 * (float(row["changed_ms"]) - float(row["unchanged_ms"]))})
    tables.write(folder, sweep, KEYS, METRICS)
    write_csv(folder / "derived/where.csv", [
        {"scene": row["tag"].split("/")[1], "setup": row["tag"].split("/")[2], "sms_of_cuda": row["sms_of_cuda"],
         "graphics_on_them_pct": row["graphics_on_them_pct"]} for row in measurements(folder, "where.csv")])
    write_csv(folder / "derived/cost_of_a_call.csv", tables.each_setup(costs, ("scene",), COST))

    # The program asks for a change right before it submits a frame. When does the isolation follow?
    isolated = {}
    for row in measurements(folder, "isolation.csv"):
        isolated.setdefault(row["name"], []).append((float(row["time"]), row["tpcs"]))
    traces, reactions = [], []
    for row in measurements(folder, "frames.csv"):
        _, scene, change = row["tag"].split("/")
        traces.append({"scene": scene, "change": change} | {
            column: row[column] for column in ("frame", "gpu_ms", "after_change", "quota", "mode")})
        if change == "quota" and row["after_change"] == "1":
            asked = float(row["done"]) - float(row["wall_ms"]) / 1000
            followed = min(when for when, tpcs in isolated[row["tag"]] if when > asked and tpcs == row["quota"])
            reactions.append({"scene": scene, "frame": row["frame"], "quota": row["quota"],
                              "isolated_after_ms": f"{1000 * (followed - asked):.0f}"})
    write_csv(folder / "derived/traces.csv", traces)
    write_csv(folder / "derived/reactions.csv", reactions)
