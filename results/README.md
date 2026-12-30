# The results in the paper

All of them were measured on December 29 and 30, 2026 (UTC) with the scripts in `experiments/`. In every setup of the paper
with a quota, `culkan-admin isolate` was running (see the main README).

| Folder | GPU | Section and figures |
| --- | --- | --- |
| `micro-rtx4090` | RTX 4090 | 7.2, figures 10 to 12 |
| `simulation-rtx4090`, `simulation-a800` | RTX 4090, A800 | 7.3, figure 13 |
| `driving-orin` | Jetson AGX Orin | 7.4, figure 14 |
| `gaming-rtx4090`, `gaming-a800`, `gaming-quotas-a800` | RTX 4090, A800 | 7.5, figure 15 |
| `vr-rtx4090` | RTX 4090 | 7.6, figures 16 and 17 |
| `figures` | | The figures, drawn from this data |

[`CLAIMS.md`](../CLAIMS.md) says which file belongs to which figure and number.

The results have more than the paper shows: setups with a one-sided quota, quotas that are not balanced, and where the
graphics work ran (`micro-rtx4090/derived/where.csv`).

The folder of each experiment has two parts:

- `raw/` has what the programs measured (`summary.csv` with one line for each run, and more), their complete output
  (`output.log`), whether each run did what it should (`runs.csv`), when graphics was isolated from how many TPCs
  (`isolation.csv`), which TPCs CUDA gets from NVIDIA's driver without a quota (`seen-by-gpu.csv`), and checksums of all
  programs (`provenance.json`).
- `derived/` has the tables made from that: `each_run.csv` and `each_setup.csv` with medians and ranges.
  `python3 reproduce.py --paper` makes them again.

## Versions

| | RTX 4090 | A800 | Jetson AGX Orin |
| --- | --- | --- | --- |
| Driver | 610.43.02 | 610.57.04 | 540.4.0 (Jetson Linux 36.4.7) |
| CUDA toolkit | 13.3 | 13.3 | 12.6 |
| Clock of the SMs | 2100 MHz | 1410 MHz | 1300.5 MHz |
| Quota of NVIDIA's driver (redirect-only) | 22 of 64 TPCs | 21 of 54 | 4 of 8 |

Culkan is the version that belongs to this artifact on all three.

The A800 is the PCIe version, with a power limit of 300 W. With a language model, it reaches this limit, and its clock
falls to about 1320 MHz.
