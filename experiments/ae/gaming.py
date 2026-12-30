"""Section 7.5: does a game render its frames in time while a language model answers for its characters?"""
from . import places, tables
from .setups import REDIRECT_ONLY, TIME_SHARING, with_quota
from .tables import Metric, measurements, percentile

FOLDER = "gaming-rtx4090"
MINUTES = 35
SETUP = "setup/gaming.sh"
KEYS = ("workload", "model", "setup")
METRICS = {
    "frames_in_time_pct": Metric("frames in time, %", True, 2, in_points=True),
    "frame_ms_p99": Metric("the GPU needs for 99% of the frames, ms", False, 2),
    "frame_ms_p50": Metric("the GPU needs for half of the frames, ms", False, 2),
    "tokens_per_s": Metric("tokens/s", True, 0),
}
BUDGET_MS = 16.667  # for a frame, at 60 frames per second

MODELS = {"Qwen2.5-1.5B": ("qwen2.5-1.5b-instruct-q4_k_m.gguf", 4), "Qwen2.5-7B": ("qwen2.5-7b-q4.gguf", 2)}

# How often the shader looks at a texture for each pixel. That decides how long a frame takes.
WORKLOADS = {
    "demanding": {"Qwen2.5-1.5B": 84, "Qwen2.5-7B": 72},
    "lighter": {"Qwen2.5-1.5B": 48, "Qwen2.5-7B": 48},
}
CULKAN = with_quota(9)  # the largest one with which all frames are in time. The others show that.
OTHER_QUOTAS = (4, 15, 20, 26, 31)
REPETITIONS, REPETITIONS_OF_OTHERS = 7, 3


def missing(files=tuple(file for file, _ in MODELS.values())):
    """What does this experiment need besides, that is not there?"""
    if not places.LLAMA_LIBRARY.exists():
        return f"There is no llama.cpp in {places.LLAMA}. {SETUP} gets it"
    lost = [file for file in files if not (places.MODELS / file).exists()]
    return f"There is no {lost[0]} in {places.MODELS}. {SETUP} gets it" if lost else ""


def run(campaign):
    def measure(name, workload, model, setup, *options, alone=False, **how):
        file, characters = MODELS[model]
        reading = [] if alone else ["--model", places.MODELS / file, "--characters", characters]
        campaign.run(name, setup, [campaign.programs / "culkan_gaming", "--texture-samples", WORKLOADS[workload][model],
                                   "--tag", name, "--summary", campaign.raw / "summary.csv",
                                   "--frames-file", campaign.raw / "frames.csv", *options, *reading], **how)

    for workload in WORKLOADS:
        for repetition in range(1, REPETITIONS + 1):
            setups = [TIME_SHARING, REDIRECT_ONLY, CULKAN]
            if repetition <= REPETITIONS_OF_OTHERS:
                setups += map(with_quota, OTHER_QUOTAS)
            for model in MODELS:
                for setup in setups:
                    measure(f"{workload}/{model}/{setup.name}/{repetition}", workload, model, setup)
                measure(f"{workload}/{model}/alone/{repetition}", workload, model, TIME_SHARING, alone=True)

    # Which TPCs does the GPU give to CUDA without a quota? NVIDIA's driver decides that.
    for model in MODELS:
        measure(f"look/{model}/{REDIRECT_ONLY.name}", "demanding", model, REDIRECT_ONLY, "--frames", 900, watch_after=12)


def make_tables(folder):
    frames = {}
    for row in measurements(folder, "frames.csv"):
        frames.setdefault(row["tag"], []).append(float(row["gpu_ms"]))
    runs = []
    for row in measurements(folder, "summary.csv"):
        workload, model, setup, repetition = (row["tag"] + "/").split("/")[:4]
        if workload != "look":
            times = frames[row["tag"]]
            runs.append({"workload": workload, "model": model, "setup": setup, "repetition": repetition,
                         "frames_in_time_pct": 100 * sum(time <= BUDGET_MS for time in times) / len(times),
                         "frame_ms_p99": percentile(times, .99), "frame_ms_p50": percentile(times, .5),
                         "tokens_per_s": float(row["tokens_per_s"]) if setup != "alone" else None})
    tables.write(folder, runs, KEYS, METRICS)
