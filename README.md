# Culkan: the artifact

This repository reproduces the evaluation (section 7) of the paper *Culkan: Demystifying and Controlling
Graphics-Compute Co-Execution on NVIDIA GPUs* (ASPLOS'27). It has the experiments, our results, and one command that
builds everything, measures, draws the figures, and compares the outcome with the paper. The library itself is in the
[`culkan`](https://github.com/Xubbbb/culkan) repository.

## In short

Put both repositories next to each other:

```bash
git clone https://github.com/Xubbbb/culkan.git
git clone https://github.com/Xubbbb/culkan-ae.git
cd culkan-ae
```

Then:

```bash
python3 reproduce.py --quick    # the basic test: does everything work here? 1 to 3 minutes
python3 reproduce.py --setup    # all experiments for your GPU. The result is runs/<GPU>/report.html
python3 reproduce.py --paper    # needs no GPU: the paper's numbers and figures from our data
```

## What you need

One of these GPUs. Each of them reproduces its own part of the paper, and you do not need the others.

| GPU | Tested with | Experiments | Time |
| --- | --- | --- | --- |
| GeForce RTX 4090 | driver 610.43.02, CUDA 13.3, Ubuntu 24.04 | `micro`, `simulation`, `gaming`, `vr` | 4 hours |
| A800, 80 GB | driver 610.57.04, CUDA 13.3, Ubuntu 22.04 | `simulation`, `gaming`, `gaming-quotas` | 2.5 hours |
| Jetson AGX Orin, 64 GB | JetPack 6.2.1, with Jetson Linux 36.4, CUDA 12.6 and TensorRT 10.3 | `driving` | 1.5 hours |

It has to be the only NVIDIA GPU that the computer or container shows, and nothing else should use it. Other drivers from
version 535 on should work, too, but we have not tried them. You also need:

- **Packages.** The CUDA toolkit is not in this list, because it comes from NVIDIA. On the Jetson, it is there already.
  ```bash
  sudo apt install git cmake g++ libvulkan-dev glslang-tools python3-matplotlib
  ```
- **Root.** The scripts call `sudo`, and ask for the password once, at the start. [Below](#why-the-scripts-need-root) is what
  for.
- **No desktop,** because it would use the GPU, too:
  ```bash
  sudo systemctl stop display-manager
  ```
- **On the Jetson,** its fastest mode:
  ```bash
  sudo nvpmodel -m 0
  ```

### For three of the experiments

`micro` and `vr` need nothing else. The others use well-known software and models, which these scripts put into
`third_party/`. `reproduce.py --setup` calls those that your GPU needs. Without `--setup`, an experiment whose software is
missing is left out. The scripts need these packages:

```bash
sudo apt install curl bzip2 python3-venv libx11-dev libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev libgl-dev libglu1-mesa-dev
```

| Script | For | What it gets | Disk | Time |
| --- | --- | --- | --- | --- |
| `setup/simulation.sh` | `simulation` | PhysX 5.10, SAPIEN and ManiSkill, built from source with our changes in `setup/patches/` | 20 GB | 30 to 60 min |
| `setup/gaming.sh` | `gaming`, `gaming-quotas` | llama.cpp and two Qwen2.5 models | 7 GB, or 45 GB for the A800 | the download |
| `setup/driving.sh` | `driving` | SegFormer-B0, prepared for TensorRT | 3 GB | 10 min |

ManiSkill also puts 0.1 GB of objects for one of its scenes into `~/.maniskill`.

## From the paper to the experiments

[`CLAIMS.md`](CLAIMS.md) lists every figure and every measured number of section 7, with the data behind it. This is the
short version:

| Section | Figures | Experiment | What it should show |
| --- | --- | --- | --- |
| 7.2 Microbenchmarks | 10, 11, 12 | `micro` | With time sharing, CUDA only gets 8% of its speed. With Culkan, its quota decides: 67% with 42 TPCs |
| 7.3 Simulation | 13 | `simulation` | 1.44 to 1.61 times as fast as time sharing on the RTX 4090, and 1.59 to 1.64 times on the A800 |
| 7.4 Driving perception | 14 | `driving` | With 4 TPCs for CUDA, every inference takes less than 33.33 ms. With time sharing, almost none does |
| 7.5 AI gaming | 15 | `gaming` | With 9 TPCs (12 on the A800), all frames are in time, and the language model keeps 42 to 63% of its speed |
| | | `gaming-quotas` | Why 12 TPCs are the best choice on the A800 |
| 7.6 VR | 16, 17 | `vr` | With 20 TPCs, both tasks meet their deadlines in all eight runs. No other balanced quota does that |

`python3 reproduce.py micro vr` only runs these two. If you interrupt it, the same command goes on where it stopped, and
repeats the runs that had a problem. To measure an experiment again from the beginning, delete its folder in `runs/<GPU>/`.

## How to read the report

`runs/<GPU>/report.html` first says how many numbers are reproduced, and which runs are missing or had a problem. Then it has
three parts:

1. **Figures:** ours and yours next to each other. Yours are also in `runs/<GPU>/figures/` as PDF files.
2. **Numbers in the text:** every sentence with a measured number, and whether your number is close enough. By default, that
   means 10%. `CLAIMS.md` lists the limits.
3. **All setups:** the complete tables, with the lowest and the highest run.

Only runs without a problem count. The scripts check for each of them: did the program end normally, did Culkan do what it
should, did the clocks stay the same, and has the driver reported no errors? `python3 reproduce.py --report runs/<GPU>` makes
the report again at any time, also while there are only some of the results.

The scripts and the report call the setups like this:

| In the paper | In the results | How the program is started |
| --- | --- | --- |
| Baseline | `time-sharing` | as it is |
| Redirect-only | `redirect-only` | with `LD_PRELOAD=libculkan.so` |
| Culkan-full | `q9` | also with `CULKAN_QUOTA=9`, while `culkan-admin isolate` runs |
| | `q9-one-sided` | the same without `culkan-admin`. This is not in the paper |

## Why the scripts need root

- **Fixed clocks** (`nvidia-smi` with `-pm`, `-lgc` and `-lmc`, or `jetson_clocks`). They are released at the end.
- **The kernel log** (`dmesg`). This is where NVIDIA's driver reports errors of the GPU.
- **`culkan-admin isolate`,** a tool of Culkan. A quota keeps CUDA off the TPCs of graphics. This tool also keeps graphics
  off the TPCs of CUDA, with a register of the GPU. It runs next to every program with a quota, and resets the register when
  it ends. If it was killed instead, `culkan-admin isolate --clear` does that. The README of `culkan` has more about it.
- **`culkan-admin verify`.** It reads from the GPU how many TPCs CUDA gets if there is no quota.

If `sudo` cannot ask for the password, because there is no terminal, set `SUDO_ASKPASS`.

A container needs `-e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics` for Vulkan, and root in it needs these
capabilities: `--cap-add SYS_ADMIN --cap-add SYS_PTRACE --cap-add SYSLOG`.

## What is here

| | |
| --- | --- |
| `reproduce.py` | The one command |
| `setup/` | Gets the software and models that three of the experiments need |
| `experiments/ae/` | One short file for each experiment, with its setups, loads and quotas. Also the figures and the paper's numbers |
| `experiments/programs/` | The programs that are measured |
| `results/` | Our results: the data behind the paper, and the figures drawn from it |
| `CLAIMS.md` | From each figure and number of the paper to its data |

To try something else, change the quotas or loads at the top of a file in `experiments/ae/`. To try your own program with
CUDA and Vulkan, start it with a quota, and the isolation in another terminal:

```bash
build/culkan/tools/culkan/culkan run --quota 20 ./program
sudo build/culkan/tools/culkan-admin/culkan-admin isolate
```

If the software for the experiments is already somewhere else, these variables say where: `CULKAN_DIR`, `LLAMA_DIR`,
`LLAMA_BUILD_DIR`, `GAMING_MODELS`, `MANISKILL_PYTHON` and `DRIVING_NETWORK` (see `experiments/ae/places.py`).

## If something does not work

| What it says | What helps |
| --- | --- |
| `Another program is using the GPU` | `nvidia-smi` shows which one |
| `There are no experiments for this GPU` | The scripts only know the three GPUs above. With several GPUs, use a container that only shows one |
| A build fails | `build/log.txt` has the complete output |
| Some runs had problems | Start the same command again. It only repeats these runs. `raw/output.log` in the folder of the experiment has everything that the programs said |

## License

[Apache License 2.0](LICENSE). What the setup scripts download has its own licenses. The Qwen2.5 models also have the Apache
License 2.0, and SegFormer-B0 has one of NVIDIA that does not allow commercial use.
