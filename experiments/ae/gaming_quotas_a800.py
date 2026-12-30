"""Section 7.5: AI gaming on an A800 with each quota from 1 to 30. It shows which of them are good ones.

The GPU takes the TPCs of a quota from all GPCs in turn, and a frame waits for the GPC that keeps the fewest of them. So
the time of a frame goes up in steps. The highest quota of each step is the best one: CUDA gets more, and graphics loses
nothing. culkan_balanced_quota() returns these.
"""
import random

from .gaming_a800 import KEYS, METRICS, SETUP, make_tables, measure, missing, reading  # noqa: F401 (some are for run.py)
from .setups import with_quota

FOLDER = "gaming-quotas-a800"
MINUTES = 27
REPETITIONS = 3
QUOTAS = range(1, 31)


def run(campaign):
    for repetition in range(1, REPETITIONS + 1):
        for quota in random.Random(repetition).sample(QUOTAS, len(QUOTAS)):
            setup = with_quota(quota)
            measure(campaign, f"7B fp16/{setup.name}/{repetition}", setup, reading("7B fp16"), frames=600)
