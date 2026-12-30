"""Section 7.3 on an A800: the same scenes, with fewer steps."""
from . import simulation
from .simulation import KEYS, METRICS, SETUP, make_tables, missing  # noqa: F401 (for run.py)

FOLDER = "simulation-a800"
MINUTES = 50
QUOTAS = (3, 5, 12, 19, 26)


def run(campaign):
    simulation.run(campaign, QUOTAS, repetitions=3, steps=150)
