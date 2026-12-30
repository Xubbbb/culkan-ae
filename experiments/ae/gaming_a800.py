"""Section 7.5 on an A800: the same game, with larger language models.

Here, a frame is left out if it is late already when it should begin. So the share of the frames that were rendered says
how often the game was in time. And the model gets 512 tokens of a text at once, which is what llama.cpp gives to the
GPU at once by default.
"""
import random

from . import gaming, places, tables
from .gaming import SETUP  # noqa: F401 (for reproduce.py)
from .setups import REDIRECT_ONLY, TIME_SHARING, with_quota
from .tables import Metric, measurements, percentile

FOLDER = "gaming-a800"
MINUTES = 55
KEYS = ("model", "setup")
METRICS = {
    "frames_rendered_pct": Metric("frames rendered, %", True, 2, in_points=True),
    "latency_ms_p99": Metric("99% of the frames within, ms", False, 2),
    "latency_ms_p50": Metric("half of the frames within, ms", False, 2),
    "tokens_per_s": Metric("tokens/s", True, 0),
}
REPETITIONS = 5
ORDER = 20260909  # Each repetition has another random order of the setups. This number decides which.

MODELS = {"7B fp16": "qwen2.5-7b-instruct-fp16-00001-of-00004.gguf",
          "14B fp16": "qwen2.5-14b-instruct-fp16-00001-of-00008.gguf"}
CULKAN = with_quota(12)  # the largest one with which all frames are in time. gaming_quotas_a800.py shows that.

# Rendering takes 12 ms of the 16.7 ms if it is alone. A run takes a minute.
GAME = ["--texture-samples", 15, "--lighting-rounds", 62, "--drop-late", 1]
FRAMES = 3600


def missing():
    return gaming.missing(MODELS.values())


def reading(model):
    """The options that let this model read. Without them, there is only the game."""
    return ["--model", places.MODELS / MODELS[model], "--characters", 4, "--tokens-at-once", 512]


def measure(campaign, name, setup, options, frames=FRAMES, **how):
    campaign.run(name, setup, [campaign.programs / "culkan_gaming", *GAME, "--frames", frames, *options, "--tag", name,
                               "--summary", campaign.raw / "summary.csv", "--frames-file", campaign.raw / "frames.csv"],
                 **how)


def run(campaign):
    for repetition in range(1, REPETITIONS + 1):
        runs = [("none/graphics-alone", TIME_SHARING, [])]
        for model in MODELS:
            runs.append((f"{model}/model-alone", TIME_SHARING, [*reading(model), "--render", 0]))
            runs += [(f"{model}/{setup.name}", setup, reading(model)) for setup in (TIME_SHARING, REDIRECT_ONLY, CULKAN)]
        random.Random(ORDER + repetition).shuffle(runs)
        for name, setup, options in runs:
            measure(campaign, f"{name}/{repetition}", setup, options)

    # Which TPCs does the GPU give to CUDA without a quota? NVIDIA's driver decides that. And can the GPU keep its clock?
    for model in MODELS:
        for setup in (TIME_SHARING, REDIRECT_ONLY):
            measure(campaign, f"look/{model}/{setup.name}", setup, reading(model), frames=2400, watch_after=40)


def make_tables(folder):
    frames = {}
    for row in measurements(folder, "frames.csv"):
        frames.setdefault(row["tag"], []).append(float(row["latency_ms"]))
    runs = []
    for row in measurements(folder, "summary.csv"):
        model, setup, repetition = row["tag"].split("/")
        if model == "look":
            continue
        run = {"model": model, "setup": setup, "repetition": repetition}
        if model != "none":
            run["tokens_per_s"] = float(row["tokens_per_s"])
        if row["tag"] in frames:
            run |= {"frames_rendered_pct": 100 - 100 * int(row["left_out"]) / int(row["frames"]),
                    "latency_ms_p99": percentile(frames[row["tag"]], .99),
                    "latency_ms_p50": percentile(frames[row["tag"]], .5)}
        runs.append(run)
    tables.write(folder, runs, KEYS, METRICS)
