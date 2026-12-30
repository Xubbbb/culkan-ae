# From the paper to the data

`python3 reproduce.py --paper` writes this file, and draws the figures from the data in `results/`.

## Figures

| Figure | What it shows | Experiment | Data in `results/` | Plot |
| --- | --- | --- | --- | --- |
| 10. Scheduling ablation | Time sharing leaves CUDA 8%. Sharing one context gives it more, and the quota decides how much. | micro (RTX 4090) | [`micro-rtx4090/derived/each_setup.csv`](results/micro-rtx4090/derived/each_setup.csv) | [PDF](results/figures/figure-10.pdf), [PNG](results/figures/figure-10.png) |
| 11. Throughput versus compute allocation | CUDA's speed follows its quota in both scenes. Graphics falls in steps, and balanced quotas are at their ends. | micro (RTX 4090) | [`micro-rtx4090/derived/each_setup.csv`](results/micro-rtx4090/derived/each_setup.csv) | [PDF](results/figures/figure-11.pdf), [PNG](results/figures/figure-11.png) |
| 12. Frame times when the quota or the mode changes | A change takes effect within about one frame. | micro (RTX 4090) | [`micro-rtx4090/derived/traces.csv`](results/micro-rtx4090/derived/traces.csv) | [PDF](results/figures/figure-12.pdf), [PNG](results/figures/figure-12.png) |
| 13. Simulation throughput | Redirection makes every scene faster, and a small quota adds to that. | simulation (RTX 4090), simulation (A800) | [`simulation-rtx4090/derived/each_setup.csv`](results/simulation-rtx4090/derived/each_setup.csv)<br>[`simulation-a800/derived/each_setup.csv`](results/simulation-a800/derived/each_setup.csv) | [PDF](results/figures/figure-13.pdf), [PNG](results/figures/figure-13.png) |
| 14. Driving-perception latency | Only with a quota do all inferences stay within the budget of 33.33 ms. | driving (Orin) | [`driving-orin/raw/times-heavy.csv`](results/driving-orin/raw/times-heavy.csv) | [PDF](results/figures/figure-14.pdf), [PNG](results/figures/figure-14.png) |
| 15. AI gaming | Only with a quota are all frames in time. The language model gets slower for that. | gaming (RTX 4090), gaming (A800) | [`gaming-rtx4090/derived/each_setup.csv`](results/gaming-rtx4090/derived/each_setup.csv)<br>[`gaming-a800/derived/each_setup.csv`](results/gaming-a800/derived/each_setup.csv) | [PDF](results/figures/figure-15.pdf), [PNG](results/figures/figure-15.png) |
| 16. VR deadline misses | With 20 TPCs for CUDA, both tasks are in time in all eight runs. | vr (RTX 4090) | [`vr-rtx4090/derived/each_run.csv`](results/vr-rtx4090/derived/each_run.csv) | [PDF](results/figures/figure-16.pdf), [PNG](results/figures/figure-16.png) |
| 17. VR quota sensitivity | Of the balanced quotas, only 20 TPCs let both tasks be in time in every run. | vr (RTX 4090) | [`vr-rtx4090/derived/each_setup.csv`](results/vr-rtx4090/derived/each_setup.csv) | [PDF](results/figures/figure-17.pdf), [PNG](results/figures/figure-17.png) |

## Numbers in the text

Each sentence of section 7 with measured numbers, and how each of them follows from the data. New measurements may differ from the paper as much as the last column says. `experiments/ae/claims.py` has the exact computation.

### 7.2 Microbenchmarks

| | Paper | Data | A new run may differ by |
| --- | ---: | ---: | ---: |
| **A frame takes approximately 25 ms alone.** <br> [`micro-rtx4090/raw/summary.csv`](results/micro-rtx4090/raw/summary.csv) | | | |
| vertex: frame, ms | 25 | 24.8 | 2.5 |
| fragment: frame, ms | 25 | 25.0 | 2.5 |
| **Default time sharing preserves 92% of standalone graphics throughput but leaves CUDA with only 8%.** <br> [`micro-rtx4090/derived/each_setup.csv`](results/micro-rtx4090/derived/each_setup.csv) | | | |
| vertex: graphics, % | 92 | 91.6 | 9.2 |
| vertex: CUDA, % | 8 | 7.7 | 1 |
| fragment: graphics, % | 92 | 91.6 | 9.2 |
| fragment: CUDA, % | 8 | 7.6 | 1 |
| **Redirect-only increases CUDA throughput by 4.9x for the vertex-bound scene and 3.5x for the fragment-bound scene, while graphics throughput falls to 56% and 71%, respectively.** <br> [`micro-rtx4090/derived/each_setup.csv`](results/micro-rtx4090/derived/each_setup.csv) | | | |
| vertex: CUDA, times time sharing | 4.9 | 4.90 | 0.49 |
| vertex: graphics, % | 56 | 56.3 | 5.6 |
| fragment: CUDA, times time sharing | 3.5 | 3.50 | 0.35 |
| fragment: graphics, % | 71 | 70.5 | 7.1 |
| **Relative to redirect-only, q=9 raises graphics throughput to 64% and 77% of solo in the two scenes, respectively.** <br> [`micro-rtx4090/derived/each_setup.csv`](results/micro-rtx4090/derived/each_setup.csv) | | | |
| vertex: graphics, % | 64 | 64.3 | 6.4 |
| fragment: graphics, % | 77 | 76.7 | 7.7 |
| **The larger quota, q=42, favors CUDA, which reaches 67% of solo in both scenes.** <br> [`micro-rtx4090/derived/each_setup.csv`](results/micro-rtx4090/derived/each_setup.csv) | | | |
| vertex: CUDA, % | 67 | 67.4 | 6.7 |
| fragment: CUDA, % | 67 | 66.9 | 6.7 |
| **Hardware checks observe the requested allocation in every run.** <br> [`micro-rtx4090/raw/runs.csv`](results/micro-rtx4090/raw/runs.csv) | | | |
| runs with a quota in which the GPU had another allocation, or that failed | 0 | 0.0 | 0 |
| **Compute throughput rises from 5% and 7% to 87% of its solo rate in the two scenes.** <br> [`micro-rtx4090/derived/each_setup.csv`](results/micro-rtx4090/derived/each_setup.csv) | | | |
| vertex, q=1: CUDA, % | 5 | 5.2 | 1 |
| vertex, q=53: CUDA, % | 87 | 86.9 | 8.7 |
| fragment, q=1: CUDA, % | 7 | 7.4 | 1 |
| fragment, q=53: CUDA, % | 87 | 86.7 | 8.7 |
| **q=20 yields nearly the same graphics throughput as q=15 (64% and 63% of solo) with five more TPCs for CUDA.** <br> [`micro-rtx4090/derived/each_setup.csv`](results/micro-rtx4090/derived/each_setup.csv) | | | |
| fragment, q=20: graphics, % | 64 | 64.4 | 6.4 |
| fragment, q=15: graphics, % | 63 | 63.2 | 6.3 |
| **Across quotas, the median sum of normalized rates spans 0.60-1.04 and 0.86-1.03, respectively.** <br> [`micro-rtx4090/derived/each_setup.csv`](results/micro-rtx4090/derived/each_setup.csv) | | | |
| vertex: least | 0.60 | 0.597 | 0.06 |
| vertex: most | 1.04 | 1.037 | 0.1 |
| fragment: least | 0.86 | 0.858 | 0.086 |
| fragment: most | 1.03 | 1.033 | 0.1 |
| **The median per-run mean host cost of asynchronous control is 1.0 us. Control commands add no measurable GPU time to a frame. With CUDA active, the host cost rises to 5.3-5.4 us.** <br> [`micro-rtx4090/derived/cost_of_a_call.csv`](results/micro-rtx4090/derived/cost_of_a_call.csv) | | | |
| without CUDA, us | 1.0 | 0.95 | 1 |
| without CUDA: a frame gets longer by, us | 0 | 0.0 | 5 |
| next to CUDA, fragment, us | 5.3 | 5.27 | 5 |
| next to CUDA, vertex, us | 5.4 | 5.38 | 5 |
| **A changed quota is fully in force 16-42 ms after the request.** <br> [`micro-rtx4090/derived/reactions.csv`](results/micro-rtx4090/derived/reactions.csv) | | | |
| least, ms | 16 | 16.0 | 16 |
| most, ms | 42 | 42.0 | 42 |
| **Alternating between q=9 and q=42 produces recurring frame-time plateaus near 31.7 and 73.9 ms for the fragment-bound scene.** <br> [`micro-rtx4090/derived/traces.csv`](results/micro-rtx4090/derived/traces.csv) | | | |
| q=9: median frame, ms | 31.7 | 31.69 | 3.2 |
| q=42: median frame, ms | 73.9 | 73.93 | 7.4 |
| **The vertex-bound scene exhibits large fluctuations, reaching 122 ms, while mode changes take effect within one frame.** <br> [`micro-rtx4090/derived/traces.csv`](results/micro-rtx4090/derived/traces.csv) | | | |
| vertex: longest frame, ms | 122 | 122.2 | 61 |
| fragment: first frames after a mode change that are more than 5% off | 0 | 0.0 | 1 |

### 7.3 Throughput: Embodied AI Simulation

| | Paper | Data | A new run may differ by |
| --- | ---: | ---: | ---: |
| **Culkan-full uses q=9 on RTX 4090 and q=5 on A800. (These are the balanced quotas with the highest mean speedup.)** <br> [`simulation-rtx4090/derived/each_setup.csv`](results/simulation-rtx4090/derived/each_setup.csv), [`simulation-a800/derived/each_setup.csv`](results/simulation-a800/derived/each_setup.csv) | | | |
| RTX 4090: best balanced quota | 9 | 9.0 | 0 |
| A800: best balanced quota | 5 | 5.0 | 0 |
| **Redirection raises throughput by 1.39-1.57x on RTX 4090 and 1.50-1.60x on A800.** <br> [`simulation-rtx4090/derived/each_setup.csv`](results/simulation-rtx4090/derived/each_setup.csv), [`simulation-a800/derived/each_setup.csv`](results/simulation-a800/derived/each_setup.csv) | | | |
| RTX 4090: least, times time sharing | 1.39 | 1.388 | 0.069 |
| RTX 4090: most, times time sharing | 1.57 | 1.571 | 0.079 |
| A800: least, times time sharing | 1.50 | 1.499 | 0.075 |
| A800: most, times time sharing | 1.60 | 1.599 | 0.08 |
| **Partitioning increases these gains to 1.44-1.61x and 1.59-1.64x.** <br> [`simulation-rtx4090/derived/each_setup.csv`](results/simulation-rtx4090/derived/each_setup.csv), [`simulation-a800/derived/each_setup.csv`](results/simulation-a800/derived/each_setup.csv) | | | |
| RTX 4090: least, times time sharing | 1.44 | 1.437 | 0.072 |
| RTX 4090: most, times time sharing | 1.61 | 1.614 | 0.081 |
| A800: least, times time sharing | 1.59 | 1.589 | 0.08 |
| A800: most, times time sharing | 1.64 | 1.635 | 0.082 |
| **Peak throughput reaches 22.6 and 11.0 thousand steps/s, respectively.** <br> [`simulation-rtx4090/derived/each_setup.csv`](results/simulation-rtx4090/derived/each_setup.csv), [`simulation-a800/derived/each_setup.csv`](results/simulation-a800/derived/each_setup.csv) | | | |
| RTX 4090: thousand steps/s | 22.6 | 22.64 | 2.3 |
| A800: thousand steps/s | 11.0 | 11.01 | 1.1 |
| **Gains persist across all four scenes.** <br> [`simulation-rtx4090/derived/each_setup.csv`](results/simulation-rtx4090/derived/each_setup.csv), [`simulation-a800/derived/each_setup.csv`](results/simulation-a800/derived/each_setup.csv) | | | |
| RTX 4090, redirection: scenes that are faster than with time sharing | 4 | 4.0 | 0 |
| RTX 4090, and partitioning: scenes that are faster than with time sharing | 4 | 4.0 | 0 |
| A800, redirection: scenes that are faster than with time sharing | 4 | 4.0 | 0 |
| A800, and partitioning: scenes that are faster than with time sharing | 4 | 4.0 | 0 |

### 7.4 Compute SLO: Driving Perception

| | Paper | Data | A new run may differ by |
| --- | ---: | ---: | ---: |
| **From seven priority/time-slice settings, we select the lowest p99 inference latency subject to preserving 60 FPS: a 4-ms compute time slice. Culkan-full uses four of eight TPCs for compute, selected from quotas q in {2,4,6}.** <br> [`driving-orin/derived/each_setup.csv`](results/driving-orin/derived/each_setup.csv) | | | |
| is a 4-ms slice the best way to share the time? (1: yes) | 1 | 1.0 | 0 |
| largest balanced quota that renders in time | 4 | 4.0 | 0 |
| **All four configurations sustain 60 FPS in every run.** <br> [`driving-orin/derived/each_setup.csv`](results/driving-orin/derived/each_setup.csv) | | | |
| time-sharing: fewest frames/s | 60 | 60.0 | 1 |
| time-sharing-4ms: fewest frames/s | 60 | 60.0 | 1 |
| redirect-only: fewest frames/s | 60 | 60.0 | 1 |
| q4: fewest frames/s | 60 | 60.0 | 1 |
| **Baseline and tuned time sharing miss the inference budget for 99.9% and 100% of samples, respectively; redirect-only misses it for 64.8%.** <br> [`driving-orin/derived/all_images.csv`](results/driving-orin/derived/all_images.csv) | | | |
| time-sharing: late inferences, % | 99.9 | 99.93 | 10 |
| time-sharing-4ms: late inferences, % | 100.0 | 100.00 | 10 |
| redirect-only: late inferences, % | 64.8 | 64.78 | 10 |
| **With partitioning, all 1,986 measured inferences finish within the budget: pooled p99 is 30.13 ms and the maximum is 30.19 ms.** <br> [`driving-orin/derived/all_images.csv`](results/driving-orin/derived/all_images.csv) | | | |
| inferences | 1986 | 1986.0 | 199 |
| late inferences | 0 | 0.0 | 20 |
| p99, ms | 30.13 | 30.125 | 3 |
| maximum, ms | 30.19 | 30.194 | 12 |
| **At the lightest 60-Hz rendering load, baseline already meets the budget; at the intermediate one, redirect-only does at p99.** <br> [`driving-orin/derived/all_images.csv`](results/driving-orin/derived/all_images.csv) | | | |
| lightest: late inferences of the baseline, % | 0 | 0.0 | 1 |
| intermediate: late inferences of the baseline, % (too many) | 77 | 76.6 | 7.7 |
| intermediate: p99 of redirect-only, ms (below 33.33) | 32.8 | 32.85 | 0.4 |
| **Across four shader loads with unpaced rendering, q=4 lowers median inference latency by 27.4-68.7% while retaining 65.1-107.4% of baseline frame rate, and keeps every inference within 33.33 ms.** <br> [`driving-orin/derived/each_setup.csv`](results/driving-orin/derived/each_setup.csv) | | | |
| least reduction, % | 27.4 | 27.38 | 5 |
| most reduction, % | 68.7 | 68.75 | 6.9 |
| fewest frames kept, % | 65.1 | 65.07 | 6.5 |
| most frames kept, % | 107.4 | 107.44 | 11 |
| late inferences, % | 0 | 0.0 | 1 |
| **Partitioning without redirection (q=6) leaves median latency near baseline (60.5 ms); combining them lowers it to 23.1 ms.** <br> [`driving-orin/derived/each_setup.csv`](results/driving-orin/derived/each_setup.csv) | | | |
| baseline: median, ms | 60.5 | 60.49 | 6.1 |
| partitioning without redirection: median, ms | 60.5 | 60.51 | 6.1 |
| both: median, ms | 23.1 | 23.09 | 2.3 |

### 7.5 Graphics SLO: AI Gaming

| | Paper | Data | A new run may differ by |
| --- | ---: | ---: | ---: |
| **The A800's 300-W limit lowers its clock to about 1.32 GHz during inference (table 3).** <br> [`gaming-a800/raw/seen-by-gpu.csv`](results/gaming-a800/raw/seen-by-gpu.csv) | | | |
| clock of the SMs, GHz | 1.32 | 1.321 | 0.13 |
| **Quota sweeps select these settings to meet the graphics budget while retaining inference throughput. (q=9 on RTX 4090 and q=12 on A800 are the largest balanced quotas that do.)** <br> [`gaming-rtx4090/derived/each_setup.csv`](results/gaming-rtx4090/derived/each_setup.csv), [`gaming-quotas-a800/derived/each_setup.csv`](results/gaming-quotas-a800/derived/each_setup.csv) | | | |
| RTX 4090: largest balanced quota with 99% of the frames in time | 9 | 9.0 | 0 |
| A800: largest balanced quota with 99% of the frames rendered | 12 | 12.0 | 0 |
| **We report demanding graphics settings where rendering alone consumes 67-78% of the 16.67-ms frame budget.** <br> [`gaming-rtx4090/derived/each_setup.csv`](results/gaming-rtx4090/derived/each_setup.csv), [`gaming-a800/derived/each_setup.csv`](results/gaming-a800/derived/each_setup.csv) | | | |
| RTX 4090: least, % | 67 | 66.9 | 6.7 |
| RTX 4090: most, % | 78 | 77.9 | 7.8 |
| A800, % | 74 | 73.6 | 7.4 |
| **Redirection improves graphics performance on both GPUs, but its p99 remains above the frame budget at these loads.** <br> [`gaming-rtx4090/derived/each_setup.csv`](results/gaming-rtx4090/derived/each_setup.csv), [`gaming-a800/derived/each_setup.csv`](results/gaming-a800/derived/each_setup.csv) | | | |
| RTX 4090: lowest p99, ms | 17.0 | 17.01 | 0.3 |
| A800: lowest p99, ms | 19.3 | 19.25 | 2.5 |
| **Partitioning lowers GPU-time p99 to 13.43-15.83 ms on RTX 4090 and completion-latency p99 to 15.05-15.10 ms on A800.** <br> [`gaming-rtx4090/derived/each_setup.csv`](results/gaming-rtx4090/derived/each_setup.csv), [`gaming-a800/derived/each_setup.csv`](results/gaming-a800/derived/each_setup.csv) | | | |
| RTX 4090: lowest, ms | 13.43 | 13.430 | 0.8 |
| A800: lowest, ms | 15.05 | 15.046 | 1.5 |
| RTX 4090: highest, ms | 15.83 | 15.834 | 0.8 |
| A800: highest, ms | 15.10 | 15.099 | 1.5 |
| **Every RTX 4090 frame at these loads stays within the GPU budget, and A800 drops no frames with partitioning.** <br> [`gaming-rtx4090/derived/each_setup.csv`](results/gaming-rtx4090/derived/each_setup.csv), [`gaming-a800/derived/each_setup.csv`](results/gaming-a800/derived/each_setup.csv) | | | |
| RTX 4090: fewest frames in time, % | 100.00 | 100.000 | 1 |
| A800: fewest frames rendered, % | 100.00 | 100.000 | 1 |
| **Culkan-full retains 42-63% of baseline prefill throughput across these four configurations.** <br> [`gaming-rtx4090/derived/each_setup.csv`](results/gaming-rtx4090/derived/each_setup.csv), [`gaming-a800/derived/each_setup.csv`](results/gaming-a800/derived/each_setup.csv) | | | |
| RTX 4090: least, % | 42 | 42.1 | 4.2 |
| RTX 4090: most, % | 63 | 63.2 | 6.3 |
| A800: least, % | 55 | 55.4 | 5.5 |
| A800: most, % | 61 | 61.5 | 6.1 |
| **In a lighter RTX 4090 experiment, where solo rendering uses 45% of the frame budget, redirect-only already stays within the GPU budget; partitioning further reduces GPU-time p99 to at most 9.1 ms while retaining 91-99% of baseline prefill throughput.** <br> [`gaming-rtx4090/derived/each_setup.csv`](results/gaming-rtx4090/derived/each_setup.csv) | | | |
| rendering alone, % | 45 | 45.0 | 4.5 |
| redirect-only: highest p99, ms (below 16.67) | 12.0 | 11.98 | 1.2 |
| highest p99, ms | 9.1 | 9.11 | 0.91 |
| tokens/s: least, % | 91 | 90.8 | 9.1 |
| tokens/s: most, % | 99 | 99.2 | 9.9 |

### 7.6 Dual SLOs: VR Rendering and Perception

| | Paper | Data | A new run may differ by |
| --- | ---: | ---: | ---: |
| **Solo rendering takes 5.6 ms; nominal and heavy perception take 6.4 and 7.2 ms.** <br> [`vr-rtx4090/derived/each_setup.csv`](results/vr-rtx4090/derived/each_setup.csv) | | | |
| rendering, ms | 5.6 | 5.64 | 0.56 |
| perception, ms | 6.4 | 6.37 | 0.64 |
| perception, ms | 7.2 | 7.23 | 0.72 |
| **At nominal load, time sharing misses up to a third of rendering deadlines; redirect-only meets both SLOs in seven of eight runs.** <br> [`vr-rtx4090/derived/each_setup.csv`](results/vr-rtx4090/derived/each_setup.csv) | | | |
| time sharing: most late frames, % | 33 | 33.4 | 10 |
| 6.4 ms, redirect-only: runs that meet both SLOs, of 8 | 7 | 7.0 | 1 |
| **Under heavy load, they meet both SLOs in only two and five runs, respectively, and up to half of the perception jobs are late.** <br> [`vr-rtx4090/derived/each_setup.csv`](results/vr-rtx4090/derived/each_setup.csv) | | | |
| 7.2 ms, time-sharing: runs that meet both SLOs, of 8 | 2 | 2.0 | 1 |
| 7.2 ms, redirect-only: runs that meet both SLOs, of 8 | 5 | 5.0 | 1 |
| most late perception jobs, % | 50 | 49.9 | 5 |
| **With q=20, Culkan-full meets both SLOs in every run: under heavy load, rendering misses are zero and perception misses have a median of 0.10% (0-1.46% across runs). Median per-run p99 latencies are 8.75 and 16.28 ms, respectively.** <br> [`vr-rtx4090/derived/each_setup.csv`](results/vr-rtx4090/derived/each_setup.csv) | | | |
| 6.4 ms, q20: runs that meet both SLOs, of 8 | 8 | 8.0 | 1 |
| 7.2 ms, q20: runs that meet both SLOs, of 8 | 8 | 8.0 | 1 |
| most late frames, % | 0 | 0.0 | 1 |
| late perception jobs: median, % | 0.10 | 0.104 | 4.9 |
| late perception jobs: least, % | 0.00 | 0.000 | 5 |
| late perception jobs: most, % | 1.46 | 1.455 | 3.5 |
| p99 of the frames, ms | 8.75 | 8.752 | 0.88 |
| p99 of the perception, ms | 16.28 | 16.277 | 1.6 |
| **No tested heavy-load setting meets a stricter 1% limit for both tasks.** <br> [`vr-rtx4090/derived/each_setup.csv`](results/vr-rtx4090/derived/each_setup.csv) | | | |
| setups in which at most 1% of both are late in every run | 0 | 0.0 | 0 |
| **Of the balanced quotas, only q=20 meets both SLOs in every run. q=9 protects rendering but violates the perception SLO in one run under nominal load and five under heavy load; larger quotas violate the rendering SLO.** <br> [`vr-rtx4090/derived/each_setup.csv`](results/vr-rtx4090/derived/each_setup.csv) | | | |
| balanced quotas that meet both SLOs in every run | 1 | 1.0 | 1 |
| q=9: most late frames, % | 0 | 0.0 | 1 |
| 6.4 ms, q9: runs that meet both SLOs, of 8 | 7 | 7.0 | 1 |
| 7.2 ms, q9: runs that meet both SLOs, of 8 | 3 | 3.0 | 1 |
| larger ones: fewest late frames, % (more than 1) | 100 | 100.0 | 10 |
| **q=20 meets both limits across solo perception latencies of 4.7-7.2 ms, but not at 8.1 ms, where the two tasks need 99% of the GPU.** <br> [`vr-rtx4090/derived/each_setup.csv`](results/vr-rtx4090/derived/each_setup.csv) | | | |
| loads at which every run meets both SLOs, of 5 | 4 | 4.0 | 1 |
| lowest load, ms | 4.7 | 4.67 | 0.47 |
| highest load, ms | 8.1 | 8.09 | 0.81 |
| 8.1 ms, q20: runs that meet both SLOs, of 8 | 0 | 0.0 | 1 |
| both tasks need so much of the GPU, % | 99 | 99.3 | 9.9 |
