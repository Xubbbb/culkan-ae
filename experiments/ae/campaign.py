"""Runs programs one after another, checks that each did what it should, and writes everything down.

If a campaign is interrupted, it goes on where it stopped when it is started again with the same folder. It then also
repeats the runs that had a problem.
"""
import datetime
import hashlib
import json
import os
import re
import subprocess
import time
from contextlib import nullcontext
from pathlib import Path

from . import gpu
from .isolation import Isolation
from .setups import Setup
from .tables import measurements, read_csv, write_csv

COLUMNS = ["name", "setup", "process", "exit_code", "seconds", "problem"]


class Campaign:
    def __init__(self, folder, programs, card: gpu.Card, culkan):
        self.raw = Path(folder).resolve() / "raw"
        self.raw.mkdir(parents=True, exist_ok=True)
        self.programs = Path(programs).resolve()  # The shaders are here as well.
        self.card, self.culkan = card, culkan
        self.forget_failed_runs()
        self.runs = read_csv(self.raw / "runs.csv")
        self.isolation = read_csv(self.raw / "isolation.csv")
        self.finished = {run["name"] for run in self.runs}
        self.errors = card.errors()  # Those from before do not count.
        self.start = time.time()

    def forget_failed_runs(self):
        """A run that had a problem or was interrupted is measured again, so nothing that it has written may stay."""
        for file in self.raw.glob("*.csv"):
            good = measurements(self.raw.parent, file.name)
            if len(good) < len(read_csv(file)):
                file.unlink()
                write_csv(file, good)

    def write_provenance(self):
        """Which GPU, driver, libraries and programs do the measurements belong to?"""
        def checksum(file):
            return hashlib.sha256(Path(file).read_bytes()).hexdigest()

        facts = {
            "date": str(datetime.date.today()),
            **self.card.facts(),
            "culkan": checksum(self.culkan.file),
            "culkan_admin": checksum(self.culkan.admin_tool),
            "programs": {program.name: checksum(program) for program in sorted(self.programs.glob("culkan_*"))
                         if program.is_file()},
        }
        (self.raw / "provenance.json").write_text(json.dumps(facts, indent=2) + "\n")

    def run(self, name, setup: Setup, command, environment=(), folder=None, watch_after=None, quota_changes=False):
        """Runs a program, unless that has happened already. With `watch_after`, culkan-admin looks at the GPU after so
        many seconds. It cannot do that and isolate CUDA from graphics at the same time."""
        if name in self.finished:
            return
        self.card.wait_until_idle()
        begin = time.time()
        with Isolation(self.culkan.admin_tool) if setup.isolated else nullcontext() as isolation:
            clean = {name: value for name, value in os.environ.items()
                     if not name.startswith("CULKAN") and name != "LD_PRELOAD"}
            program = subprocess.Popen(list(map(str, command)),
                                       env=clean | self.culkan.environment(setup) | dict(environment),
                                       cwd=folder or self.programs, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True)
            seen = self.watch(name, setup, watch_after) if watch_after else ""
            try:
                output = program.communicate(timeout=900)[0]
            except subprocess.TimeoutExpired:
                program.kill()
                output = program.communicate()[0] + "\nThis took too long, so it was stopped.\n"
        seconds = round(time.time() - begin, 1)
        problems = [f"exit code {program.returncode}" if program.returncode else "",
                    problem_with_culkan(output, setup),
                    isolation.problem(output, None if quota_changes else setup.quota) if isolation else "",
                    "" if self.card.clocks_are_right() else "the clocks have changed",
                    *self.new_errors()]
        problem = "; ".join(filter(None, problems))

        self.runs.append(dict(zip(COLUMNS, [name, setup.name, program.pid, program.returncode, seconds, problem])))
        write_csv(self.raw / "runs.csv", self.runs)
        if isolation:
            self.isolation += [{"name": name, "time": f"{when:.3f}", "tpcs": tpcs} for when, tpcs in isolation.states()]
            write_csv(self.raw / "isolation.csv", self.isolation)
        with open(self.raw / "output.log", "a") as log:
            log.write(f"### {name} ({setup.name}, process {program.pid})\n{output}{seen}{isolation or ''}\n")
        minutes = (time.time() - self.start) / 60
        print(f"[{minutes:5.1f} min] {name}{': ' + problem.upper() if problem else ''}", flush=True)
        if problem:
            print("".join(f"    | {line}\n" for line in output.splitlines()[-6:]), end="", flush=True)

    def new_errors(self):
        """What the driver has written about the GPU to the kernel log since the last look."""
        new = [line for line in self.card.errors() if line not in self.errors]
        self.errors += new
        return new

    def watch(self, name, setup, delay):
        """Which TPCs does the GPU really give to compute work? Only root can see that."""
        time.sleep(delay)
        clock, power = self.card.clock_and_power()
        result = gpu.as_root(self.culkan.admin_tool, "verify", "--seconds", 2)
        rows = re.findall(r"^\s*(\d+)\s+(\d+)\s+([\d.]+)%\s*$", result.stdout, re.MULTILINE)
        seen = read_csv(self.raw / "seen-by-gpu.csv")
        quota, tpcs, share = rows[0] if rows else ("", "", "")
        seen.append(dict(name=name, quota_wanted=setup.quota, quota_in_gpu=quota, compute_tpcs=tpcs,
                         share_of_samples=share, works=int(result.returncode == 0), sm_clock_mhz=clock, watts=power))
        write_csv(self.raw / "seen-by-gpu.csv", seen)
        return result.stdout + result.stderr

    def finish(self):
        """Prints what went wrong. Returns how much that was."""
        problems = [f"{run['name']}: {run['problem']}" for run in self.runs if run["problem"]]
        problems += self.new_errors()  # An error can come a moment after the end of the last run.
        print(f"{len(self.runs)} runs, {len(problems)} problems")
        for problem in problems:
            print(f"  {problem}")
        return len(problems)


def problem_with_culkan(output, setup: Setup):
    """Did Culkan do what the setup says? The programs print its status at the end."""
    if not setup.share:
        return ""
    state = re.search(r"Culkan: (\w+),(\d+),(\w+),([\w-]*),(\d*)", output)
    if not state:
        return "it does not say what Culkan did"
    sharing, channels, partition, _, quota = state.groups()
    works = sharing == "active" and int(channels) >= 8
    if setup.quota is not None:
        works = works and partition == "active" and quota
    return "" if works else f"Culkan did something else: {state[0]}"
