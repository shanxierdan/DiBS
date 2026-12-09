"""Time a full Sudoku set through a loaded FlatZinc backend batch entry.

Gecode reuses one process. Chuffed uses a persistent parent and fork-isolated
children because its global solver state cannot safely reset between models.
Neither backend is launched by MiniZinc once per puzzle.
"""

from __future__ import annotations

from experiments.repro_paths import dependencies
import argparse
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'experiments/choco/results/forum1905_test_comparison_20261027'
FZN = BASE / 'solver_landscape/flatzinc'
TEST = BASE / 'test_input.tsv'
BINARIES = {
    'gecode': (dependencies() / 'gecode-build/bin/fzn-gecode'),
    'chuffed': (dependencies() / 'chuffed-build/fzn-chuffed'),
}
SOLUTION = re.compile(r'x\s*=\s*array1d\([^\[]*\[([^\]]+)\]\);')
MARKER = re.compile(r'%%%dibs-puzzle-end: (\d+)')
TIMER = re.compile(r'DIBS_BATCH_WORK_MS,(\d+),([0-9.]+)')


def run(solver: str, output: Path, limit: int | None = None) -> dict:
    entries = [line.split('\t') for line in TEST.read_text().splitlines()]
    if limit is not None:
        entries = entries[:limit]
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / f'{solver}.manifest'
    manifest.write_text('\n'.join(str(FZN / solver / f'{i:04d}.fzn')
                                  for i in range(len(entries))) + '\n')
    binary = BINARIES[solver]
    result = subprocess.run([str(binary), '--dibs-batch', str(manifest)],
                            capture_output=True, text=True, timeout=max(60, len(entries)),
                            check=True)
    (output / f'{solver}.stdout.log').write_text(result.stdout)
    (output / f'{solver}.stderr.log').write_text(result.stderr)
    solutions = [''.join(part.strip() for part in value.split(','))
                 for value in SOLUTION.findall(result.stdout)]
    markers = [int(value) for value in MARKER.findall(result.stdout)]
    if len(solutions) != len(entries) or markers != list(range(len(entries))):
        raise ValueError(f'{solver}: missing or reordered solutions')
    for i, (solution, (_, expected)) in enumerate(zip(solutions, entries)):
        if solution != expected:
            raise ValueError(f'{solver}: wrong solution at {i}')
    match = TIMER.search(result.stderr)
    if match is None or int(match.group(1)) != len(entries):
        raise ValueError(f'{solver}: missing batch timer')
    report = {
        'solver': solver, 'puzzles': len(entries),
        'work_ms': float(match.group(2)),
        'session': 'same-process' if solver == 'gecode' else 'persistent-parent-fork-per-puzzle',
        'valid_solutions': len(entries),
    }
    (output / f'{solver}.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('solver', choices=BINARIES)
    parser.add_argument('output', type=Path)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    print(json.dumps(run(args.solver, args.output, args.limit)), flush=True)


if __name__ == '__main__':
    main()
