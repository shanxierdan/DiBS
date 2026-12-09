"""Counter-only pass over the exact Chuffed + DiBS FlatZinc inputs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import subprocess
from pathlib import Path

from .bench_batch_flatzinc import SOLUTION, TEST

STAT = re.compile(r'%%%mzn-stat: (\w+)=([^\n]+)')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    expected = [line.split('\t')[1] for line in TEST.read_text().splitlines()]
    paths = [Path(line) for line in args.manifest.read_text().splitlines()]
    if len(paths) != 1500 or len(expected) != 1500:
        raise ValueError('Manifest or input length mismatch')
    output = args.output / 'chuffed_guided_counters.csv'
    rows = []
    with output.open('w', newline='') as handle:
        writer = csv.DictWriter(handle,
                                fieldnames=['id', 'nodes', 'failures', 'backtracks',
                                            'backjumps', 'restarts'])
        writer.writeheader()
        for i, (path, solution) in enumerate(zip(paths, expected)):
            result = subprocess.run([str(args.binary), '-s', str(path)],
                                    capture_output=True, text=True,
                                    timeout=60, check=True)
            match = SOLUTION.search(result.stdout)
            if match is None or ''.join(s.strip() for s in match.group(1).split(',')) != solution:
                raise ValueError(f'Wrong or missing solution at {i}')
            stats = dict(STAT.findall(result.stdout))
            row = {'id': i, **{key: stats[key] for key in writer.fieldnames[1:]}}
            writer.writerow(row)
            rows.append(row)
            if (i + 1) % 250 == 0:
                handle.flush()
                print(f'{i + 1}/1500', flush=True)
    report = {'puzzles': len(rows), 'correct_solutions': len(rows)}
    for key in ('nodes', 'backtracks'):
        values = sorted(int(row[key]) for row in rows)
        report[key] = {'sum': sum(values), 'mean': statistics.mean(values),
                       'median': statistics.median(values),
                       'p95': values[math.ceil(.95 * len(values)) - 1]}
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
