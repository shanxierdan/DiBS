"""JaCoP first-value DiBS pilot; worker uses the solver's SimpleSelect path."""

from __future__ import annotations

from experiments.repro_paths import dependencies, java_tool
import argparse
import csv
import json
import re
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from experiments.choco.constraint_diffusion.branch_model import BranchTraceModel, local_domains
from experiments.choco.constraint_diffusion.run_integrated_batch import (
    RECORD_BYTES, decode_batch, read_exact,
)
from experiments.choco.benchmarks.solver_pregate import PuzzleGate

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'experiments/choco/results/unified_search_db_20261027'
CHECKPOINT = BASE / 'medium_search_high_student/best.pt'
INPUT = BASE / 'gecode_raw_grid_short_20261031/sample.tsv'
JDK = java_tool('java').parent
JAR = (dependencies() / 'solvers/jacop-4.7.0.jar')


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, default=INPUT)
    p.add_argument('--output', type=Path, default=BASE / 'jacop_dibs_pilot_20261101')
    p.add_argument('--device', default='cpu')
    p.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--repeats', type=int, default=2)
    p.add_argument('--cpu-cores', default='0-3')
    p.add_argument('--classes', type=Path, help='Reusable compiled worker directory')
    p.add_argument('--pregate-threshold', type=float)
    p.add_argument('--methods', nargs='+', choices=('native', 'root_min', 'root_model'),
                   default=['native', 'root_min', 'root_model'])
    args = p.parse_args()
    gate = PuzzleGate(args.pregate_threshold) if args.pregate_threshold is not None else None
    args.output.mkdir(parents=True, exist_ok=True)
    classes = args.classes or args.output / 'classes'
    classes.mkdir(parents=True, exist_ok=True)
    source = ROOT / 'experiments/choco/benchmarks/JaCoPBatchRoot.java'
    compiled = classes / 'JaCoPBatchRoot.class'
    if not compiled.exists() or compiled.stat().st_mtime_ns < source.stat().st_mtime_ns:
        subprocess.run(['taskset', '-c', args.cpu_cores, str(JDK / 'javac'),
                        '-cp', str(JAR), '-d', str(classes), str(source)], check=True)
    device = torch.device(args.device)
    model = None
    if 'root_model' in args.methods:
        torch.set_num_threads(4)
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model = BranchTraceModel(**checkpoint.get('architecture', {})).to(device).eval()
        model.load_state_dict(checkpoint['model'])
        with torch.no_grad():
            warm = torch.zeros((min(args.batch_size, 32), 81), dtype=torch.long, device=device)
            model.score(warm, torch.ones((len(warm), 81, 9), dtype=torch.uint8, device=device),
                        torch.zeros(len(warm), dtype=torch.long, device=device),
                        torch.ones((len(warm), 2), dtype=torch.long, device=device))
            if device.type == 'cuda': torch.cuda.synchronize(device)
    expected_count = sum(1 for _ in args.input.open())
    reports = []
    methods = tuple(args.methods)
    for rep in range(args.repeats):
        for position in range(len(methods)):
            method = methods[(position + rep) % len(methods)]
            mode = 'native' if method == 'native' else 'root'
            output = args.output / f'{method}_rep{rep}.csv'
            stderr = args.output / f'{method}_rep{rep}.stderr.log'
            started = time.perf_counter()
            with stderr.open('w') as errors:
                proc = subprocess.Popen(['taskset', '-c', args.cpu_cores, str(JDK / 'java'),
                                         '-Xmx8g', '-cp', f'{classes}:{JAR}', 'JaCoPBatchRoot',
                                         str(args.input), str(output), str(args.batch_size), mode],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=errors, bufsize=0)
                infer_ms = 0.0
                queried = 0
                nonminimum = 0
                batches = 0
                try:
                    with torch.no_grad():
                        while True:
                            count = struct.unpack('>I', read_exact(proc.stdout, 4))[0]
                            if count == 0: break
                            payload = read_exact(proc.stdout, count * RECORD_BYTES)
                            puzzle, grid, domains, cells, digits, valid = decode_batch(payload, count)
                            if method == 'root_min':
                                reply = digits[:, 0].astype(np.uint8)
                            elif method == 'root_model':
                                assert model is not None
                                tick = time.perf_counter()
                                query = (gate.batch_mask(puzzle) if gate else np.ones(count, dtype=bool))
                                selected = np.flatnonzero(query)
                                queried += len(selected)
                                reply = digits[:, 0].astype(np.uint8)
                                if len(selected):
                                    k = int(valid[selected].sum(1).max())
                                    g = torch.from_numpy(grid[selected]).to(device)
                                    d = torch.from_numpy(domains[selected]).to(device)
                                    if checkpoint.get('input_domains', 'exact') == 'local':
                                        d = local_domains(g)
                                    c = torch.from_numpy(cells[selected]).to(device)
                                    a = torch.from_numpy(digits[selected, :k]).to(device)
                                    clue = torch.from_numpy(puzzle[selected] != 0).to(device)
                                    costs, _ = model.score(g, d, c, a, 1, clue)
                                    scores = costs.cpu().numpy()
                                    scores[~valid[selected, :k]] = np.inf
                                    reply[selected] = digits[selected, scores.argmin(1)].astype(np.uint8)
                                infer_ms += 1000 * (time.perf_counter() - tick)
                            else:
                                raise ValueError(method)
                            nonminimum += int(np.count_nonzero(reply != digits[:, 0]))
                            proc.stdin.write(reply.tobytes())
                            proc.stdin.flush()
                            batches += 1
                    proc.stdin.close()
                    if proc.wait(timeout=120): raise RuntimeError(f'{method} worker failed')
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait()
            rows = list(csv.DictReader(output.open()))
            marker = re.search(r'WORK_MS,(\d+),([0-9.]+)', stderr.read_text())
            if len(rows) != expected_count or not marker or int(marker[1]) != expected_count:
                raise ValueError(f'{method}: incomplete output')
            if any(r['valid'] != '1' for r in rows): raise ValueError('Invalid solution')
            report = {'rep': rep, 'method': method, 'puzzles': expected_count,
                      'nodes': sum(int(r['nodes']) for r in rows),
                      'backtracks': sum(int(r['backtracks']) for r in rows),
                      'root_matches': sum(int(r['root_match']) for r in rows),
                      'work_ms': float(marker[2]),
                      'process_ms': round(1000 * (time.perf_counter() - started), 3),
                      'inference_ms': round(infer_ms, 3),
                      'queries': queried,
                      'pregate_threshold': args.pregate_threshold,
                      'chosen_nonminimum': nonminimum, 'batches': batches}
            reports.append(report)
            print(json.dumps(report), flush=True)
    (args.output / 'report.json').write_text(json.dumps(reports, indent=2) + '\n')


if __name__ == '__main__': main()
