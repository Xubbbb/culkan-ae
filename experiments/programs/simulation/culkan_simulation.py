#!/usr/bin/env python3
"""The simulation benchmark (section 7.3 of the paper): how many steps does a robot simulation do per second?

ManiSkill simulates many robots with PhysX (CUDA), and renders what each of them sees with SAPIEN (Vulkan). In this
experiment, it does both at the same time: while the physics computes a step, the images of the step before are
rendered. So the program needs a version of ManiSkill that can do that: setup/simulation.sh gets it.
"""
import argparse
import csv
import ctypes
import statistics
import subprocess
from pathlib import Path
from time import perf_counter, time

import gymnasium
import mani_skill.envs  # noqa: F401 (This registers the scenes.)
import numpy
import torch

STATES = ("off", "waiting", "active", "inactive")


class CulkanStatus(ctypes.Structure):
    """culkan_status_t in culkan.h."""

    _fields_ = [("chip", ctypes.c_char * 16), ("address", ctypes.c_char * 16), ("tpcs", ctypes.c_uint32),
                ("gpcs", ctypes.c_uint32), ("sharing", ctypes.c_int), ("sharing_reason", ctypes.c_int),
                ("channels", ctypes.c_uint32), ("partition", ctypes.c_int), ("partition_reason", ctypes.c_int),
                ("mode", ctypes.c_int), ("quota", ctypes.c_uint32), ("cap", ctypes.c_int)]


def culkan_status():
    """What Culkan does in this process. The library is preloaded, so it may not be there."""
    status = CulkanStatus()
    try:
        ctypes.CDLL(None).culkan_get_status(0, ctypes.byref(status))
    except AttributeError:
        pass
    partitioned = STATES[status.partition] != "off"
    return (STATES[status.sharing], status.channels, STATES[status.partition],
            ("intra-sm", "inter-sm")[status.mode] if partitioned else "", status.quota if partitioned else "")


class GpuUse:
    """How busy is the GPU meanwhile? If it had little to do, nothing could make it faster."""

    def __enter__(self):
        self.program = subprocess.Popen(
            ["nvidia-smi", "-lms", "100", "--query-gpu=utilization.gpu,power.draw", "--format=csv,noheader,nounits"],
            stdout=subprocess.PIPE, text=True)
        return self

    def __exit__(self, *_):
        self.program.terminate()
        samples = [line.split(",") for line in self.program.communicate()[0].splitlines() if line.count(",") == 1]
        self.percent = statistics.median(float(sample[0]) for sample in samples)
        self.watts = statistics.median(float(sample[1]) for sample in samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", default="PickCube-v1")
    parser.add_argument("--robots", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=40)
    parser.add_argument("--seed", type=int, default=2022)
    parser.add_argument("--tag", default="")
    parser.add_argument("--summary", type=Path)
    options = parser.parse_args()

    simulation = gymnasium.make(options.scene, num_envs=options.robots, obs_mode="rgb", sim_backend="physx_cuda",
                                render_backend="gpu", async_step=True, async_render_stream="dedicated")
    inner = simulation.unwrapped
    simulation.reset(seed=options.seed)

    # Random movements, but the same ones in every run.
    random = numpy.random.default_rng(options.seed)
    shape = numpy.asarray(simulation.action_space.sample()).shape
    movements = [torch.from_numpy(random.uniform(-1, 1, size=shape).astype(numpy.float32)).to(inner.device)
                 for _ in range(64)]
    length = simulation.spec.max_episode_steps or options.steps  # of one attempt at the task

    def step(number):
        inner.step_async(movements[number % len(movements)])
        return inner.step_wait()

    step(0)
    simulation.reset(seed=options.seed)
    for number in range(options.warmup):
        step(number)
    torch.cuda.synchronize()

    simulation.reset(seed=options.seed)
    images_before = inner._async_n_render_consumes
    milliseconds = []
    with GpuUse() as gpu:
        begin, start = time(), perf_counter()
        for number in range(options.steps):
            if number and number % length == 0:
                simulation.reset(seed=options.seed + number // length)
                torch.cuda.synchronize()
            before = perf_counter()
            step(number)
            milliseconds.append((perf_counter() - before) * 1000)
        torch.cuda.synchronize()
        seconds = perf_counter() - start
        end = time()
    images = inner._async_n_render_consumes - images_before
    if images < options.steps:
        raise SystemExit(f"only {images} of {options.steps} steps were rendered")

    status = culkan_status()
    steps_per_second = options.robots * options.steps / seconds
    print(f"{options.tag}: {steps_per_second:.1f} steps/s, {statistics.median(milliseconds):.2f} ms for all robots. "
          f"The GPU is busy {gpu.percent:.0f}% of the time, with {gpu.watts:.0f} W")
    print("  Culkan: " + ",".join(map(str, status)))
    print(f"  Measured from {begin:.3f} to {end:.3f}")
    if options.summary:
        is_new = not options.summary.exists()
        with open(options.summary, "a", newline="") as file:
            output = csv.writer(file)
            if is_new:
                output.writerow(["tag", "scene", "robots", "steps", "env_steps_per_s", "step_ms_median", "gpu_percent",
                                 "gpu_watts", "sharing", "channels", "partition", "mode", "quota"])
            output.writerow([options.tag, options.scene, options.robots, options.steps, f"{steps_per_second:.2f}",
                             f"{statistics.median(milliseconds):.4f}", gpu.percent, gpu.watts, *status])
    simulation.close()


if __name__ == "__main__":
    main()
