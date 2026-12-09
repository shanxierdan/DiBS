"""Combine regenerated Sudoku timings with first-round search counters."""

import argparse
import csv
import json
import math
from pathlib import Path
import re
from statistics import mean, median


CSV_FILES = {
    "choco": "choco.csv",
    "choco_lcg": "choco_lcg.csv",
    "choco_dibs": "results.csv",
    "choco_lcg_dibs": "results.csv",
    "gecode": "native_rep0.csv",
    "gecode_dibs": "root_model_rep0.csv",
    "jacop": "native_rep0.csv",
    "jacop_dibs": "root_model_rep0.csv",
    "ortools": "result.csv",
    "ortools_dibs": "result.csv",
}
ACE_COUNTERS = re.compile(r"^ACE_STATS,(\d+),(\d+),\d+,(\d+),\d+$", re.M)


def rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def summarize(values):
    values = sorted(values)
    return {"mean": mean(values), "median": median(values),
            "p95": values[math.ceil(.95 * len(values)) - 1]}


def counters(root, name, chuffed_native, chuffed_guided):
    folder = root / name
    if name.startswith("ace"):
        values = ACE_COUNTERS.findall((folder / "stderr.log").read_text())
        return [(int(i), int(n), int(b)) for i, n, b in values]
    if name.startswith("chuffed"):
        path = chuffed_guided if name.endswith("_dibs") else chuffed_native
    else:
        path = folder / CSV_FILES[name]
    events = "branches" if name.startswith("ortools") else "nodes"
    if name.startswith("gecode"):
        # The completed Gecode DFS includes one solved leaf in addition to failures.
        return [(int(r["id"]), int(r[events]), int(r["failures"]) + 1) for r in rows(path)]
    return [(int(r["id"]), int(r[events]), int(r["backtracks"])) for r in rows(path)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--chuffed-native", type=Path, required=True)
    p.add_argument("--chuffed-guided", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    timing = json.loads((a.run / "summary.json").read_text())
    report = {}
    for name, stats in timing.items():
        records = counters(a.run / "rep000", name, a.chuffed_native, a.chuffed_guided)
        expected_ids = list(range(1500))
        if sorted(record[0] for record in records) != expected_ids:
            raise ValueError(f"{name}: missing or duplicated puzzle IDs")
        report[name] = {
            "time_s": {key: stats[key + "_ms"] / 1000 for key in ("mean", "median", "p95")},
            "search_events": summarize(record[1] for record in records),
            "backtracks": summarize(record[2] for record in records),
        }
    for name, record in report.items():
        if name.endswith("_dibs"):
            native = report[name.removesuffix("_dibs")]
            record["savings_percent"] = {
                metric: 100 * (1 - record[metric]["mean"] / native[metric]["mean"])
                for metric in ("time_s", "search_events", "backtracks")
            }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
