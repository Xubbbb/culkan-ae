#!/usr/bin/env python3
"""Only runs experiments, without building anything before. reproduce.py is the usual way.

    python3 experiments/run.py micro vr --culkan build/culkan --programs build/experiments --to runs/today

Each experiment gets a folder in there, with the measurements in raw/ and the tables made from them in derived/. If
it is interrupted, the same command goes on where it stopped.
"""
import argparse
import sys
import traceback
from pathlib import Path

from ae import gpu, quick
from ae.campaign import Campaign
from ae.plan import EXPERIMENTS
from ae.setups import Culkan


def run(card, experiments, culkan, programs, to):
    """Runs these experiments (modules) and makes their tables. Returns how many problems there were."""
    failures = 0
    culkan = Culkan(culkan)
    with card:
        for number, experiment in enumerate(experiments, 1):
            folder = Path(to) / experiment.FOLDER
            campaign = Campaign(folder, programs, card, culkan)
            campaign.write_provenance()
            print(f"== {experiment.FOLDER} ({number} of {len(experiments)})", flush=True)
            try:
                experiment.run(campaign)
                failures += campaign.finish()
                experiment.make_tables(folder)
            except Exception:  # whatever it is, the other experiments can still run
                traceback.print_exc()
                failures += 1
    return failures


def main():
    card = gpu.find()
    experiments = EXPERIMENTS[card.folder] | {"quick": quick}
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiments", nargs="+", choices=experiments, metavar="experiment", help=" or ".join(experiments))
    parser.add_argument("--culkan", required=True, help="the folder in which Culkan was built")
    parser.add_argument("--programs", required=True, help="the folder in which the experiments were built")
    parser.add_argument("--to", required=True, help="the folder for the results")
    options = parser.parse_args()
    gpu.get_root()
    sys.exit(bool(run(card, [experiments[name] for name in options.experiments], options.culkan, options.programs, options.to)))


if __name__ == "__main__":
    main()
