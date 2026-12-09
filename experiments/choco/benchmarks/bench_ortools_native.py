"""Direct Python CP-SAT Sudoku baseline, with one solver worker per puzzle."""

from __future__ import annotations

from experiments.repro_paths import dependencies
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(dependencies() / 'solvers/ortools_py'))
from ortools.sat.python import cp_model  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'experiments/choco/results/forum1905_test_comparison_20261027'
OUT = BASE / 'solver_landscape'


def main():
    puzzles = [line.split('\t') for line in (BASE / 'test_input.tsv').read_text().splitlines()]
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 0
    build_ms = solve_ms = 0.0
    started = time.perf_counter()
    with (OUT / 'ortools_native.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['id', 'valid', 'time_ms', 'build_ms', 'solve_ms',
                         'nodes', 'decisions', 'backtracks', 'conflicts'])
        for i, (puzzle, expected) in enumerate(puzzles):
            begin = time.perf_counter()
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
            built = time.perf_counter()
            status = solver.solve(model)
            solved = time.perf_counter()
            if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                raise ValueError(f'CP-SAT unsolved at {i}: {status}')
            actual = ''.join(str(solver.value(value)) for value in x)
            if actual != expected:
                raise ValueError(f'CP-SAT wrong answer at {i}')
            one_build = 1000 * (built - begin)
            one_solve = 1000 * (solved - built)
            build_ms += one_build
            solve_ms += one_solve
            writer.writerow([i, 1, round(one_build + one_solve, 3),
                             round(one_build, 3), round(one_solve, 3), '',
                             solver.num_branches, '', solver.num_conflicts])
    report = {'solver': 'OR-Tools CP-SAT 9.15 native Python', 'puzzles': len(puzzles),
              'workers': 1, 'work_ms': round(1000 * (time.perf_counter() - started), 3),
              'build_sum_ms': round(build_ms, 3), 'solve_sum_ms': round(solve_ms, 3)}
    (OUT / 'ortools_native.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
