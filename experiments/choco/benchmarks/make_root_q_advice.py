"""Score solver-selected root cells with the existing DiBS action-cost model."""

from __future__ import annotations

from experiments.repro_paths import dependencies, java_tool
import argparse
import json
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from experiments.choco.constraint_diffusion.branch_model import BranchTraceModel, local_domains
from experiments.choco.constraint_diffusion.run_integrated_batch import RECORD_BYTES
from experiments.choco.benchmarks.make_dibs_completion_advice import simple_domains
from experiments.choco.benchmarks.solver_pregate import PuzzleGate

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'experiments/choco/results/unified_search_db_20261027'
CHECKPOINT = BASE / 'medium_search_high_student/best.pt'


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--cells', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda:7')
    p.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--choco-root', action='store_true')
    p.add_argument('--pregate-threshold', type=float)
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    all_entries = [line.split('\t') for line in args.input.read_text().splitlines()]
    all_cells = [int(line) for line in args.cells.read_text().splitlines()]
    if len(all_cells) != len(all_entries) or any(c < 0 or c >= 81 for c in all_cells):
        raise ValueError('Invalid root cells')
    gate_started = time.perf_counter()
    gate = PuzzleGate(args.pregate_threshold) if args.pregate_threshold is not None else None
    selected_indices = (np.flatnonzero(gate.batch_mask([row[0] for row in all_entries])).tolist()
                        if gate else list(range(len(all_entries))))
    gate_ms = 1000 * (time.perf_counter() - gate_started)
    entries = [all_entries[i] for i in selected_indices]
    cells = [all_cells[i] for i in selected_indices]
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = BranchTraceModel(**checkpoint.get('architecture', {})).to(device).eval()
    model.load_state_dict(checkpoint['model'])
    with torch.no_grad():
        z = torch.zeros((min(args.batch_size, 128), 81), dtype=torch.long, device=device)
        model.score(z, torch.ones((*z.shape, 9), dtype=torch.uint8, device=device),
                    torch.zeros(len(z), dtype=torch.long, device=device),
                    torch.ones((len(z), 2), dtype=torch.long, device=device))
        if device.type == 'cuda': torch.cuda.synchronize(device)
    started = time.perf_counter()
    root_records = None
    root_ms = 0.0
    if args.choco_root:
        cache = (dependencies() / 'choco')
        jdk = java_tool('java').parent
        jar = cache / 'choco.jar'
        source = ROOT / 'experiments/choco/benchmarks/ChocoRootFeatureDump.java'
        target = cache / 'ChocoRootFeatureDump.class'
        if not target.exists() or target.stat().st_mtime_ns < source.stat().st_mtime_ns:
            subprocess.run([str(jdk / 'javac'), '-cp', str(jar), '-d', str(cache), str(source)], check=True)
        tick = time.perf_counter()
        selected_input = args.output.with_suffix('.selected.tsv')
        selected_input.write_text('\n'.join('\t'.join(row) for row in entries) + '\n')
        result = subprocess.run([str(jdk / 'java'), '-Xmx8g', '-cp', f'{cache}:{jar}',
                                 'ChocoRootFeatureDump', str(selected_input)],
                                stdout=subprocess.PIPE, check=True)
        root_ms = 1000 * (time.perf_counter() - tick)
        raw = memoryview(result.stdout)
        pos = 0
        root_records = []
        for _ in entries:
            if struct.unpack_from('>I', raw, pos)[0] != 1: raise ValueError('Root count')
            pos += 4
            root_records.append(bytes(raw[pos:pos+RECORD_BYTES]))
            pos += RECORD_BYTES
        if struct.unpack_from('>I', raw, pos)[0] != 0: raise ValueError('Root terminator')
    advice = []
    model_ms = 0.0
    correct = 0
    with torch.no_grad():
        for offset in range(0, len(entries), args.batch_size):
            block = entries[offset:offset+args.batch_size]
            selected = np.asarray(cells[offset:offset+len(block)], dtype=np.int64)
            if root_records is None:
                grid, domains = simple_domains([row[0] for row in block])
            else:
                records = root_records[offset:offset+len(block)]
                grid = np.asarray([[v-48 for v in r[81:162]] for r in records], dtype=np.int64)
                masks = np.asarray([[int.from_bytes(r[162+2*i:164+2*i], 'big')
                                     for i in range(81)] for r in records], dtype=np.uint16)
                domains = ((masks[:, :, None] >> np.arange(1, 10)) & 1).astype(np.uint8)
            legal = domains[np.arange(len(block)), selected]
            sizes = legal.sum(1)
            if np.any(sizes == 0): raise ValueError('Empty root domain')
            width = int(sizes.max())
            digits = np.zeros((len(block), width), dtype=np.int64)
            valid = np.arange(width)[None, :] < sizes[:, None]
            for i in range(len(block)):
                values = np.flatnonzero(legal[i]) + 1
                digits[i, :len(values)] = values
                digits[i, len(values):] = values[0]
            tick = time.perf_counter()
            g = torch.from_numpy(grid).to(device)
            d = torch.from_numpy(domains).to(device)
            if checkpoint.get('input_domains', 'exact') == 'local':
                d = local_domains(g)
            c = torch.from_numpy(selected).to(device)
            a = torch.from_numpy(digits).to(device)
            clue = torch.from_numpy(np.asarray([[v != '0' for v in row[0]]
                                                 for row in block], dtype=bool)).to(device)
            scores, _ = model.score(g, d, c, a, 1, clue)
            values = scores.cpu().numpy()
            values[~valid] = np.inf
            chosen = digits[np.arange(len(block)), values.argmin(1)]
            model_ms += 1000 * (time.perf_counter()-tick)
            for row, cell, digit in zip(block, selected, chosen):
                advice.append(f'{cell}\t{digit}')
                correct += int(row[1][cell] == str(digit))
    all_advice = ['-1\t0'] * len(all_entries)
    for i, row in zip(selected_indices, advice):
        all_advice[i] = row
    args.output.write_text('\n'.join(all_advice)+'\n')
    report = {'puzzles': len(all_entries), 'queries': len(entries),
              'pregate_threshold': args.pregate_threshold,
              'gate_ms': round(gate_ms,3),
              'work_ms': round(gate_ms + 1000*(time.perf_counter()-started),3),
              'root_capture_ms': round(root_ms,3), 'model_ms': round(model_ms,3),
              'root_solution_digit_rate': correct/len(entries) if entries else None,
              'scope': 'Choco AC root state' if args.choco_root else 'clue-elimination state'}
    args.output.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__ == '__main__': main()
