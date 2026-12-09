"""CP-SAT DiBS root hint pilot with native automatic search preserved."""

from __future__ import annotations

from experiments.repro_paths import dependencies
import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(dependencies() / 'solvers/ortools_py'))
from ortools.sat.python import cp_model  # noqa: E402
from experiments.choco.benchmarks.collect_cpsat_log_counters import SEARCH

ROOT = Path(__file__).resolve().parents[3]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--advice', type=Path)
    p.add_argument('--multi-advice', type=Path, help='JSONL ranked DiBS hints')
    p.add_argument('--top-k', type=int, default=1)
    p.add_argument('--hint-search', action='store_true',
                   help='Use CP-SAT HINT_SEARCH so supplied DiBS hints drive the search.')
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    entries = [line.split('\t') for line in args.input.read_text().splitlines()]
    advice = ([tuple(map(int, line.split('\t'))) for line in args.advice.read_text().splitlines()]
              if args.advice else None)
    multi = ([json.loads(line) for line in args.multi_advice.read_text().splitlines()]
             if args.multi_advice else None)
    if advice is not None and multi is not None: raise ValueError('Choose one advice format')
    if advice is not None and len(advice) != len(entries): raise ValueError('Advice length')
    if multi is not None and len(multi) != len(entries): raise ValueError('Multi-advice length')
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 0
    solver.parameters.log_search_progress = True
    solver.parameters.log_to_response = True
    solver.parameters.log_to_stdout = False
    total_start = time.perf_counter()
    total_branches = total_backtracks = total_conflicts = 0
    total_build_ms = total_solve_ms = 0.0
    used = 0
    with args.output.open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['id', 'valid', 'time_ms', 'build_ms', 'solve_ms',
                         'branches', 'backtracks', 'conflicts', 'hinted'])
        for i, (puzzle, expected) in enumerate(entries):
            started = time.perf_counter()
            model = cp_model.CpModel()
            x = [model.new_int_var(1, 9, f'x{cell}') for cell in range(81)]
            for cell, clue in enumerate(puzzle):
                if clue != '0': model.add(x[cell] == int(clue))
            for u in range(9):
                model.add_all_different([x[9 * u + j] for j in range(9)])
                model.add_all_different([x[9 * j + u] for j in range(9)])
                model.add_all_different([x[(3 * (u // 3) + j // 3) * 9 +
                                           3 * (u % 3) + j % 3] for j in range(9)])
            hinted = 0
            if advice is not None:
                cell, digit = advice[i]
                if 0 <= cell < 81 and 1 <= digit <= 9 and puzzle[cell] == '0':
                    model.add_hint(x[cell], digit)
                    hinted = 1
                    used += 1
            elif multi is not None:
                for item in multi[i][:args.top_k]:
                    cell, digit = item['cell'], item['digit']
                    if 0 <= cell < 81 and 1 <= digit <= 9 and puzzle[cell] == '0':
                        model.add_hint(x[cell], digit)
                        hinted += 1
                        used += 1
            built = time.perf_counter()
            solver.parameters.search_branching = (cp_model.HINT_SEARCH if args.hint_search and hinted
                                                  else cp_model.AUTOMATIC_SEARCH)
            status = solver.solve(model)
            solved = time.perf_counter()
            if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                raise ValueError(f'Unsolved {i}')
            actual = ''.join(str(solver.value(v)) for v in x)
            if actual != expected: raise ValueError(f'Wrong solution {i}')
            match = SEARCH.search(solver.response_proto.solve_log)
            if match is None: raise ValueError(f'Missing Backtrack counter at {i}')
            backtracks = int(match.group(1).split()[5].replace("'", ''))
            branches = solver.num_branches
            conflicts = solver.num_conflicts
            total_branches += branches
            total_backtracks += backtracks
            total_conflicts += conflicts
            total_build_ms += 1000 * (built - started)
            total_solve_ms += 1000 * (solved - built)
            writer.writerow([i, 1, round(1000 * (time.perf_counter() - started), 3),
                             round(1000 * (built - started), 3),
                             round(1000 * (solved - built), 3),
                             branches, backtracks, conflicts, hinted])
    report = {'puzzles': len(entries), 'work_ms': round(1000 * (time.perf_counter() - total_start), 3),
              'branches': total_branches, 'backtracks': total_backtracks,
              'conflicts': total_conflicts, 'hinted': used,
              'build_ms': round(total_build_ms, 3),
              'solve_ms': round(total_solve_ms, 3),
              'search_branching': 'HINT_SEARCH' if args.hint_search else 'AUTOMATIC_SEARCH',
              'top_k': args.top_k if multi is not None else (1 if advice else 0),
              'single_worker': True}
    args.output.with_suffix('.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__': main()
