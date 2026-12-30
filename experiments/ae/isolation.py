"""Strict isolation: culkan-admin keeps graphics off the TPCs that CUDA gets from its quota.

A quota alone only limits CUDA. Graphics can still use CUDA's TPCs whenever they are free, and a new kernel then has to
wait until graphics has left them.
"""
import re
import subprocess
import threading
import time

from . import gpu

LONGEST_CHANGE = 0.2  # in seconds. That is how long the isolation can be gone when the quota changes.


class Isolation:
    """While this is entered, culkan-admin isolates every program that uses Culkan with a quota."""

    # The tool ends when the pipe closes. So it also ends if this script is killed, and never leaves anything behind.
    SCRIPT = '"$0" isolate & read -r _; kill -TERM $!; wait $!'

    def __init__(self, tool):
        self.tool = tool
        self.log = []  # what it has said, and when

    def __enter__(self):
        self.program = subprocess.Popen([*gpu.sudo(), "bash", "-c", self.SCRIPT, str(self.tool)], text=True,
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.listener = threading.Thread(target=self._listen)
        self.listener.start()
        return self

    def __exit__(self, *_):
        self.program.stdin.close()
        self.listener.join()
        self.program.wait()

    def _listen(self):
        for line in self.program.stdout:
            self.log.append((time.time(), line.rstrip()))

    def states(self):
        """Since when has graphics stayed off how many TPCs?"""
        states = []
        for when, line in self.log:
            isolated = re.match(r"Quota (\d+): graphics stays off", line)
            if isolated or line.startswith(("Quota", "Waiting", "Stopped")):
                states.append((when, int(isolated[1]) if isolated else 0))
        return states

    def problem(self, output, quota=None):
        """Has graphics stayed off this many TPCs during the whole measurement? The programs say when that was. If the
        program changes its quota meanwhile, any number is right, and none for a moment: before the isolation follows to a
        lower quota, graphics gets all TPCs back."""
        measured = re.search(r"Measured from ([\d.]+) to ([\d.]+)", output)
        if not measured:
            return "it does not say when it was measured"
        start, end = map(float, measured.groups())
        states = self.states()
        if not quota:
            ends = [when for when, _ in states[1:]] + [end]
            states = [state for state, until in zip(states, ends) if state[1] or until - state[0] > LONGEST_CHANGE]
        at_start = [tpcs for when, tpcs in states if when <= start][-1:]
        meanwhile = [tpcs for when, tpcs in states if start < when < end]
        if at_start and all(tpcs == (quota or tpcs) > 0 for tpcs in at_start + meanwhile):
            return ""
        first = next((when for when, tpcs in states if tpcs), None)
        return "graphics was not isolated all the time" + (f" ({first - start:+.2f} s)" if first else "")

    def __str__(self):
        return "".join(f"  [{when:.3f}] {line}\n" for when, line in self.log)
