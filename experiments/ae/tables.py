"""The tables that every experiment makes from its measurements: one with each run, and one with each setup."""
import csv
import math
import statistics
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Metric:
    title: str  # for people
    more_is_better: bool
    digits: int  # after the point, for people. The tables have two more.
    in_points: bool = False  # Shares can be 0, so two of them are compared in percentage points.


def read_csv(file):
    if not Path(file).exists():
        return []
    with open(file, newline="") as lines:
        return list(csv.DictReader(lines))


def measurements(folder, file):
    """The rows of raw/<file> that count: those of runs that are complete and had no problem"""
    fine = {run["name"] for run in read_csv(folder / "raw/runs.csv") if not run["problem"]}
    return [row for row in read_csv(folder / "raw" / file) if row.get("name", row.get("tag")) in fine]


def write_csv(file, rows):
    if not rows:
        return
    Path(file).parent.mkdir(parents=True, exist_ok=True)
    with open(file, "w", newline="") as output:
        writer = csv.DictWriter(output, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def percentile(values, share):
    """The smallest value that is at least as large as this share of them."""
    return sorted(values)[max(1, math.ceil(share * len(values))) - 1]


def each_setup(runs, keys, metrics, in_time=None):
    """The median, the lowest and the highest value of all runs with the same keys, for each metric. `in_time` says
    whether a run meets its deadlines. Then the table also says how many did."""
    setups = {}
    for run in runs:
        setups.setdefault(tuple(run[key] for key in keys), []).append(run)
    table = []
    for names, of_setup in setups.items():
        row = dict(zip(keys, names)) | {"runs": len(of_setup)}
        if in_time:
            row["runs_in_time"] = sum(map(in_time, of_setup))
        for name, metric in metrics.items():
            values = [run[name] for run in of_setup if run.get(name) is not None]
            for end, value in (("", statistics.median), ("_min", min), ("_max", max)):
                row[name + end] = f"{value(values):.{metric.digits + 2}f}" if values else ""
        table.append(row)
    return table


def write(folder, runs, keys, metrics, in_time=None):
    """Writes both tables. Returns the second one."""
    columns = [*keys, "repetition", *metrics]
    write_csv(folder / "derived/each_run.csv", [
        {column: "" if run.get(column) is None else f"{run[column]:.{metrics[column].digits + 2}f}" if column in metrics
         else run[column] for column in columns} for run in runs])
    table = each_setup(runs, keys, metrics, in_time)
    write_csv(folder / "derived/each_setup.csv", table)
    return table
