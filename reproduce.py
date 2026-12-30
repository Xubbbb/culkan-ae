#!/usr/bin/env python3
"""Reproduces the evaluation (section 7) of the Culkan paper.

    python3 reproduce.py --quick     the basic test: does everything work on this GPU? It takes 1 to 3 minutes
    python3 reproduce.py --setup     all experiments for this GPU: gets the software and models that they need, builds,
                                     measures, draws the figures, and compares
    python3 reproduce.py             the same, but leaves out the experiments whose software or models are missing
    python3 reproduce.py micro vr    only some of them
    python3 reproduce.py --paper     without a GPU: the numbers and figures of the paper, from the data in results/
    python3 reproduce.py --report runs/rtx4090    only the report, from measurements that are already there

The report (report.html) shows each figure and each number of the paper next to yours. If a run is interrupted, the same
command goes on where it stopped.
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "experiments"))

from ae import gpu, places, quick, report  # noqa: E402
from ae.plan import EXPERIMENTS  # noqa: E402
from run import run  # noqa: E402

BUILD = HERE / "build"


def step(what):
    print(f"\n\033[1m{what}\033[0m", flush=True)


def call(*command):
    """Runs a command, and only shows what it says if it fails."""
    done = subprocess.run(list(map(str, command)), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    with open(BUILD / "log.txt", "a") as log:
        log.write(f"$ {' '.join(map(str, command))}\n{done.stdout}\n")
    if done.returncode:
        raise SystemExit(f"{done.stdout[-3000:]}\nThis did not work: {' '.join(map(str, command))}\nREADME.md says what has "
                         f"to be installed. {BUILD}/log.txt has the complete output.")


def build():
    if not (places.CULKAN / "include/culkan/culkan.h").exists():
        raise SystemExit(f"There is no Culkan in {places.CULKAN}. Put its repository there, or set CULKAN_DIR to it")
    step("Building Culkan and the experiments")
    BUILD.mkdir(exist_ok=True)
    jobs = ["-j", os.cpu_count()]
    call("cmake", "-S", places.CULKAN, "-B", BUILD / "culkan")
    call("cmake", "--build", BUILD / "culkan", *jobs)
    llama = places.LLAMA if places.LLAMA_LIBRARY.exists() else ""  # Without it, the gaming benchmark is left out.
    call("cmake", "-S", HERE / "experiments", "-B", BUILD / "experiments", f"-DCULKAN_DIR={places.CULKAN}",
         f"-DLLAMA_DIR={llama}", f"-DLLAMA_BUILD_DIR={places.LLAMA_BUILD}")
    call("cmake", "--build", BUILD / "experiments", *jobs)
    print(f"Done. The programs are in {BUILD}")


def choose(card, names, setup):
    """Which experiments can run here? Says which ones cannot, and what they need. With `setup`, gets that first."""
    all_of_them = EXPERIMENTS[card.folder]
    if unknown := set(names) - set(all_of_them):
        raise SystemExit(f"On this GPU, there is no {' and no '.join(sorted(unknown))}. There is: {', '.join(all_of_them)}")
    chosen = []
    for name, experiment in all_of_them.items():
        if names and name not in names:
            continue
        lost = getattr(experiment, "missing", str)()
        if lost and setup:
            print(f"  {name:<14} {experiment.SETUP} gets what it needs", flush=True)
            if subprocess.run([HERE / experiment.SETUP]).returncode:
                raise SystemExit(f"{experiment.SETUP} did not work. The same command goes on where it stopped")
            lost = experiment.missing()
        print(f"  {name:<14} {'left out: ' + lost if lost else f'about {experiment.MINUTES} minutes'}")
        if not lost:
            chosen.append(experiment)
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    names = list(dict.fromkeys(name for experiments in EXPERIMENTS.values() for name in experiments))
    parser.add_argument("experiments", nargs="*", metavar="experiment", help=f"one or more of {', '.join(names)}. Without any, all for this GPU")
    parser.add_argument("--quick", action="store_true", help="only the basic test")
    parser.add_argument("--setup", action="store_true", help="first get the software and models that are missing")
    parser.add_argument("--paper", action="store_true", help="check the paper's numbers, and draw its figures")
    parser.add_argument("--report", type=Path, metavar="FOLDER", help="only make the report for these measurements")
    parser.add_argument("--to", type=Path, help="the folder for the results. By default, it is runs/ and the GPU")
    options = parser.parse_args()

    if options.paper:
        sys.exit(report.check_paper(HERE))
    if options.report:
        sys.exit(report.write(options.report))

    card = gpu.find()
    gpu.get_root()
    to = options.to or HERE / "runs" / card.folder
    step(f"Experiments on the {gpu.ask('name')}")
    if options.quick:
        print("  basic test     about a minute")
        experiments = [quick]
        shutil.rmtree(to / quick.FOLDER, ignore_errors=True)  # This one always starts from the beginning.
    else:
        experiments = choose(card, options.experiments, options.setup)
    if not experiments:
        raise SystemExit("There is nothing to run")
    if not report.can_draw():
        print(f"  {report.NO_MATPLOTLIB}")
    build()
    step(f"Measuring. The results go to {to}")
    failures = run(card, experiments, BUILD / "culkan", BUILD / "experiments", to)
    if options.quick:
        works = quick.verdict(to / quick.FOLDER, card.folder) and not failures
        print("\nThe basic test has passed." if works else "\nTHE BASIC TEST HAS FAILED.")
        sys.exit(not works)
    step("Drawing and comparing")
    sys.exit(report.write(to) or bool(failures))


if __name__ == "__main__":
    main()
