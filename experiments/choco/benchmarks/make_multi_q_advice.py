"""Create several consistent root hints from one batched, frozen DiBS model."""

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


def root_states(input_path: Path, puzzles: list[str]) -> tuple[np.ndarray, np.ndarray, float]:
    cache = (dependencies() / 'choco')
    jdk = java_tool('java').parent
    jar = cache / 'choco.jar'
    source = ROOT / 'experiments/choco/benchmarks/ChocoRootFeatureDump.java'
    target = cache / 'ChocoRootFeatureDump.class'
    if not target.exists() or target.stat().st_mtime_ns < source.stat().st_mtime_ns:
        subprocess.run([str(jdk / 'javac'), '-cp', str(jar), '-d', str(cache), str(source)], check=True)
    tick = time.perf_counter()
    raw = memoryview(subprocess.check_output([str(jdk / 'java'), '-Xmx8g',
                                              '-cp', f'{cache}:{jar}',
                                              'ChocoRootFeatureDump', str(input_path)]))
    elapsed = 1000 * (time.perf_counter() - tick)
    grid = np.zeros((len(puzzles), 81), dtype=np.int64)
    domains = np.zeros((len(puzzles), 81, 9), dtype=np.uint8)
    pos = 0
    for i in range(len(puzzles)):
        if struct.unpack_from('>I', raw, pos)[0] != 1: raise ValueError('Bad root count')
        pos += 4
        record = raw[pos:pos + RECORD_BYTES]
        pos += RECORD_BYTES
        if bytes(record[:81]).decode() != puzzles[i]: raise ValueError('Root order mismatch')
        grid[i] = np.frombuffer(record[81:162], dtype=np.uint8) - 48
        masks = np.frombuffer(record[162:324], dtype='>u2')
        domains[i] = ((masks[:, None] >> np.arange(1, 10)) & 1).astype(np.uint8)
    if struct.unpack_from('>I', raw, pos)[0] != 0: raise ValueError('Missing terminator')
    return grid, domains, elapsed


def compatible(existing: list[dict], cell: int, digit: int) -> bool:
    r, c = divmod(cell, 9)
    for item in existing:
        other = item['cell']
        rr, cc = divmod(other, 9)
        if item['digit'] == digit and (r == rr or c == cc or
                                       (r // 3 == rr // 3 and c // 3 == cc // 3)):
            return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--candidate-cells', type=int, default=8)
    parser.add_argument('--choco-root', action='store_true')
    parser.add_argument('--pregate-threshold', type=float,
                        help='Apply existing puzzle-only Choco pregate to limit model calls')
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    all_entries = [line.split('\t') for line in args.input.read_text().splitlines()]
    selected_indices = list(range(len(all_entries)))
    gate_started = time.perf_counter()
    if args.pregate_threshold is not None:
        gate = PuzzleGate(args.pregate_threshold)
        selected_indices = np.flatnonzero(gate.batch_mask([row[0] for row in all_entries])).tolist()
    gate_ms = 1000 * (time.perf_counter() - gate_started)
    entries = [all_entries[i] for i in selected_indices]
    puzzles = [row[0] for row in entries]
    if any(len(row) != 2 or len(row[0]) != 81 for row in entries):
        raise ValueError('Expected puzzle and solution TSV')
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = BranchTraceModel(**checkpoint.get('architecture', {})).to(device).eval()
    model.load_state_dict(checkpoint['model'])
    with torch.no_grad():
        warm = torch.zeros((16, 81), dtype=torch.long, device=device)
        model.score(warm, torch.ones((16, 81, 9), dtype=torch.uint8, device=device),
                    torch.zeros(16, dtype=torch.long, device=device),
                    torch.ones((16, 2), dtype=torch.long, device=device))
        if device.type == 'cuda': torch.cuda.synchronize(device)
    started = time.perf_counter()
    if args.choco_root:
        selected_input = args.output.with_suffix('.selected.tsv')
        selected_input.write_text('\n'.join('\t'.join(row) for row in entries) + '\n')
        grid, domains, root_ms = root_states(selected_input, puzzles)
    else:
        grid, domains = simple_domains(puzzles)
        root_ms = 0.0
    generated = []
    score_ms = 0.0
    for offset in range(0, len(entries), args.batch_size):
        end = min(len(entries), offset + args.batch_size)
        cells = []
        for i in range(offset, end):
            sizes = domains[i].sum(-1)
            options = np.flatnonzero(sizes > 1)
            options = sorted(options, key=lambda c: (int(sizes[c]), int(c)))
            cells.append(options[:args.candidate_cells])
        mapping = [(i, int(cell)) for i, selected in enumerate(cells) for cell in selected]
        if not mapping:
            generated.extend([] for _ in range(end - offset))
            continue
        local = np.array([i for i, _ in mapping], dtype=np.int64)
        targets = np.array([c for _, c in mapping], dtype=np.int64)
        legal = domains[offset + local, targets]
        width = int(legal.sum(-1).max())
        digits = np.ones((len(mapping), width), dtype=np.int64)
        valid = np.zeros_like(digits, dtype=bool)
        for j, row in enumerate(legal):
            values = np.flatnonzero(row) + 1
            digits[j, :len(values)] = values
            valid[j, :len(values)] = True
        tick = time.perf_counter()
        with torch.no_grad():
            g = torch.from_numpy(grid[offset + local]).to(device)
            d = torch.from_numpy(domains[offset + local]).to(device)
            if checkpoint.get('input_domains', 'exact') == 'local':
                d = local_domains(g)
            c = torch.from_numpy(targets).to(device)
            a = torch.from_numpy(digits).to(device)
            clue = torch.from_numpy(np.array([[v != '0' for v in puzzles[offset + i]]
                                               for i in local], dtype=bool)).to(device)
            scores, _ = model.score(g, d, c, a, 1, clue)
            costs = scores.cpu().numpy()
        score_ms += 1000 * (time.perf_counter() - tick)
        costs[~valid] = np.inf
        ranked = [[] for _ in range(end - offset)]
        for j, (i, cell) in enumerate(mapping):
            order = np.argsort(costs[j])
            first, second = order[:2]
            ranked[i].append({'cell': cell, 'digit': int(digits[j, first]),
                              'margin': float(costs[j, second] - costs[j, first])})
        for choices in ranked:
            choices.sort(key=lambda item: -item['margin'])
            selected = []
            for item in choices:
                if compatible(selected, item['cell'], item['digit']):
                    selected.append(item)
            generated.append(selected)
    all_generated = [[] for _ in all_entries]
    for index, hints in zip(selected_indices, generated):
        all_generated[index] = hints
    args.output.write_text('\n'.join(json.dumps(row) for row in all_generated) + '\n')
    report = {'puzzles': len(all_entries), 'queries': len(entries),
              'pregate_threshold': args.pregate_threshold,
              'candidate_cells': args.candidate_cells,
              'mean_hints_per_query': sum(map(len, generated)) / len(generated) if generated else 0,
              'gate_ms': round(gate_ms, 3), 'root_ms': round(root_ms, 3),
              'score_ms': round(score_ms, 3),
              'work_ms': round(gate_ms + 1000 * (time.perf_counter() - started), 3),
              'scope': 'Choco AC root' if args.choco_root else 'clue elimination',
              'checkpoint': str(args.checkpoint), 'training': 'none'}
    args.output.with_suffix('.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__': main()
