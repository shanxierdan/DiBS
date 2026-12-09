"""Small, batched Gecode root-value experiment using the existing DiBS model."""

from __future__ import annotations

from experiments.repro_paths import dependencies
import argparse
import csv
import json
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from experiments.choco.constraint_diffusion.branch_model import BranchTraceModel, local_domains
from experiments.choco.constraint_diffusion.run_integrated_batch import decode_batch, read_exact, RECORD_BYTES
from experiments.choco.benchmarks.solver_pregate import PuzzleGate

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'experiments/choco/results/unified_search_db_20261027'
INPUT = BASE / 'gecode_raw_grid_short_20261031/sample.tsv'
CHECKPOINT = BASE / 'medium_search_high_student/best.pt'
BIN = (dependencies() / 'gecode-batch-root')


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, default=BASE / 'gecode_dibs_pilot_20261031')
    p.add_argument('--input', type=Path, default=INPUT)
    p.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    p.add_argument('--device', default='cuda:3')
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--cpu-cores', default='0-3')
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--methods', nargs='+', choices=('native', 'root_min', 'root_model'),
                   default=['native', 'root_min', 'root_model'])
    p.add_argument('--pregate-threshold', type=float)
    args = p.parse_args()
    gate = PuzzleGate(args.pregate_threshold) if args.pregate_threshold is not None else None
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model = None
    if 'root_model' in args.methods:
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model = BranchTraceModel(**checkpoint.get('architecture', {})).to(device).eval()
        model.load_state_dict(checkpoint['model'])
        with torch.no_grad():
            warm = torch.zeros((min(args.batch_size, 128), 81), dtype=torch.long, device=device)
            model.score(warm, torch.ones((len(warm), 81, 9), dtype=torch.uint8, device=device),
                        torch.zeros(len(warm), dtype=torch.long, device=device),
                        torch.ones((len(warm), 2), dtype=torch.long, device=device))
            if device.type == 'cuda': torch.cuda.synchronize(device)
    expected = [line.split('\t')[1] for line in args.input.read_text().splitlines()]
    reports = []
    methods = tuple(args.methods)
    for run in range(args.repeats * len(methods)):
        rep, position = divmod(run, len(methods))
        method = methods[(position + rep) % len(methods)]
        mode = 'native' if method == 'native' else 'root'
        output = args.output / f'{method}_rep{rep}.csv'
        started = time.perf_counter()
        stderr = args.output / f'{method}_rep{rep}.stderr.log'
        with stderr.open('w') as errors:
            proc = subprocess.Popen(['taskset', '-c', args.cpu_cores, str(BIN),
                                     str(args.input), str(output), str(args.batch_size), mode],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=errors, bufsize=0)
            inference_ms = 0.0
            queried = 0
            batches = 0
            nonminimum = 0
            try:
                with torch.no_grad():
                    while True:
                        count = struct.unpack('>I', read_exact(proc.stdout, 4))[0]
                        if count == 0: break
                        payload = read_exact(proc.stdout, count * RECORD_BYTES)
                        puzzle, grid, domains, cells, digits, valid = decode_batch(payload, count)
                        if method == 'root_min':
                            reply = digits[:, 0].astype(np.uint8)
                        else:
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
                            inference_ms += 1000 * (time.perf_counter() - tick)
                        nonminimum += int(np.count_nonzero(reply != digits[:, 0]))
                        proc.stdin.write(reply.tobytes())
                        proc.stdin.flush()
                        batches += 1
                proc.stdin.close()
                if proc.wait(timeout=90): raise RuntimeError(f'{method} worker failed')
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
        rows = list(csv.DictReader(output.open()))
        if len(rows) != len(expected) or any(r['valid'] != '1' for r in rows):
            raise ValueError(f'{method} validation failed')
        marker = stderr.read_text().strip().split(',')
        if marker[:2] != ['WORK_MS', str(len(expected))]:
            raise ValueError(f'{method} missing worker timer')
        report = {'rep': rep, 'method': method, 'puzzles': len(rows),
                  'nodes': sum(int(r['nodes']) for r in rows),
                  'root_matches': sum(int(r['root_match']) for r in rows),
                  'worker_ms': float(marker[2]),
                  'process_ms': round(1000 * (time.perf_counter() - started), 3),
                  'inference_ms': round(inference_ms, 3), 'batches': batches,
                  'queries': queried,
                  'pregate_threshold': args.pregate_threshold,
                  'chosen_nonminimum': nonminimum}
        reports.append(report)
        print(json.dumps(report), flush=True)
    (args.output / 'report.json').write_text(json.dumps(reports, indent=2) + '\n')


if __name__ == '__main__': main()
