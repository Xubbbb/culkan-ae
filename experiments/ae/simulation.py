"""Section 7.3: how many steps does a robot simulation do per second?"""
import subprocess

from . import places, tables
from .setups import REDIRECT_ONLY, TIME_SHARING, with_quota
from .tables import Metric, measurements, write_csv

FOLDER = "simulation-rtx4090"
MINUTES = 65
SETUP = "setup/simulation.sh"
KEYS = ("scene", "setup")
METRICS = {"steps_per_s": Metric("steps/s", True, 0)}

# As many robots as keep the GPU busy at least 90% of the time with time sharing. The last two scenes have two
# cameras for each robot.
ROBOTS = {"PickCube-v1": 1024, "PushCube-v1": 1024, "StackCube-v1": 128, "PickSingleYCB-v1": 128}
SECONDS_TO_START = 20  # until a simulation is under way

QUOTAS = (2, 4, 9, 20, 31)

# Is ManiSkill there, and does it have the objects for the last scene?
IS_COMPLETE = """
import sys, mani_skill.envs
from mani_skill.utils.assets.data import is_data_source_downloaded
sys.exit(not is_data_source_downloaded("ycb"))
"""


def missing():
    python = places.MANISKILL_PYTHON
    if python.exists() and subprocess.run([python, "-c", IS_COMPLETE], capture_output=True).returncode == 0:
        return ""
    return f"There is no complete ManiSkill for {python}. {SETUP} gets it"


def run(campaign, quotas=QUOTAS, repetitions=5, steps=300):
    program = places.REPOSITORY / "experiments/programs/simulation/culkan_simulation.py"

    def measure(name, scene, setup, *options, **how):
        campaign.run(name, setup, [places.MANISKILL_PYTHON, program, "--scene", scene, "--robots", ROBOTS[scene], "--steps", steps,
                                   "--tag", name, "--summary", campaign.raw / "summary.csv", *options],
                     folder=campaign.raw, **how)

    for repetition in range(1, repetitions + 1):
        for scene in ROBOTS:
            for setup in (TIME_SHARING, REDIRECT_ONLY, *map(with_quota, quotas)):
                measure(f"{scene}/{setup.name}/{repetition}", scene, setup)

    # Which TPCs does the GPU give to CUDA without a quota? NVIDIA's driver decides that.
    for scene in ROBOTS:
        measure(f"look/{scene}/{REDIRECT_ONLY.name}", scene, REDIRECT_ONLY, "--steps", 600, watch_after=SECONDS_TO_START)


def make_tables(folder):
    runs = []
    for row in measurements(folder, "summary.csv"):
        scene, setup, repetition = (row["tag"] + "/").split("/")[:3]
        if scene != "look":
            runs.append({"scene": scene, "setup": setup, "repetition": repetition,
                         "steps_per_s": float(row["env_steps_per_s"])})
    table = tables.write(folder, runs, KEYS, METRICS)
    alone = {row["scene"]: float(row["steps_per_s"]) for row in table if row["setup"] == TIME_SHARING.name}
    write_csv(folder / "derived/each_setup.csv", [
        row | {"speedup": f"{float(row['steps_per_s']) / alone[row['scene']]:.4f}"} for row in table if row["scene"] in alone])
