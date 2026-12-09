"""Read CP-SAT 9.15's native Backtrack counter from its one-worker search log.

This is a counter-only pass. It reproduces bench_ortools_native.py's model and
parameters, and checks native branches/conflicts against the original CSV.
"""

from __future__ import annotations

from experiments.repro_paths import dependencies
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(dependencies() / 'solvers/ortools_py'))
from ortools.sat.python import cp_model  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'experiments/choco/results/forum1905_test_comparison_20261027'
PREVIOUS = ROOT / 'experiments/choco/results/unified_search_db_20261027/experiment1_process_metrics_20261030/rep0/ortools/ortools_native.csv'
OUT = ROOT / 'experiments/choco/results/unified_search_db_20261027/instrumented_counters_20261031'
SEARCH = re.compile(r"Search stats\s+Bools\s+Conflicts\s+Branches\s+Restarts\s+BacktrackToRoot\s+Backtrack\s+BoolPropag\s+IntegerPropag\s*\n\s*'main':\s+((?:[\d']+\s+){7}[\d']+)")


def build(puzzle: str):
    model = cp_model.CpModel()
    x = [model.new_int_var(1, 9, f'x{cell}') for cell in range(81)]
    for cell, value in enumerate(puzzle):
        if value != '0':
            model.add(x[cell] == int(value))
    for r in range(9):
        model.add_all_different([x[9 * r + c] for c in range(9)])
    for c in range(9):
        model.add_all_different([x[9 * r + c] for r in range(9)])
    for br in range(3):
        for bc in range(3):
            model.add_all_different([x[9 * (3 * br + dr) + 3 * bc + dc]
                                     for dr in range(3) for dc in range(3)])
    return model, x


def main() -> None:
    puzzles = [line.split('\t') for line in (BASE / 'test_input.tsv').read_text().splitlines()]
    with PREVIOUS.open(newline='') as f:
        previous = list(csv.DictReader(f))
    assert len(puzzles) == len(previous) == 1500
    OUT.mkdir(parents=True, exist_ok=True)
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 0
    solver.parameters.log_search_progress = True
    solver.parameters.log_to_response = True
    solver.parameters.log_to_stdout = False
    rows = []
    with (OUT / 'ortools_counters.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['id', 'branches', 'conflicts', 'restarts', 'backtracks_to_root', 'backtracks'])
        writer.writeheader()
        for i, (puzzle, expected) in enumerate(puzzles):
            model, x = build(puzzle)
            status = solver.solve(model)
            if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                raise ValueError(f'CP-SAT unsolved at {i}')
            if ''.join(str(solver.value(v)) for v in x) != expected:
                raise ValueError(f'CP-SAT solution mismatch at {i}')
            match = SEARCH.search(solver.response_proto.solve_log)
            if match is None:
                raise ValueError(f'CP-SAT missing search stats at {i}')
            _, conflicts, branches, restarts, root, backtracks, _, _ = [int(v.replace("'", '')) for v in match.group(1).split()]
            if branches != solver.num_branches or conflicts != solver.num_conflicts:
                raise ValueError(f'CP-SAT log/response mismatch at {i}')
            if branches != int(previous[i]['decisions']) or conflicts != int(previous[i]['conflicts']):
                raise ValueError(f'CP-SAT original counter mismatch at {i}')
            row = {'id': i, 'branches': branches, 'conflicts': conflicts, 'restarts': restarts,
                   'backtracks_to_root': root, 'backtracks': backtracks}
            writer.writerow(row)
            rows.append(row)
            if (i + 1) % 250 == 0:
                f.flush()
                print('ortools', i + 1, '/', len(puzzles), flush=True)
    values = sorted(row['backtracks'] for row in rows)
    report = {'solver': 'OR-Tools CP-SAT 9.15', 'puzzles': len(rows),
              'validated_solutions_and_native_counters': True,
              'backtracks_mean': sum(values) / len(values),
              'backtracks_median': (values[749] + values[750]) / 2,
              'backtracks_p95': values[1424], 'backtracks_sum': sum(values),
              'counter_definition': 'native one-worker SAT Backtrack calls that lower the decision level; BacktrackToRoot is a subset'}
    (OUT / 'ortools_counters.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
