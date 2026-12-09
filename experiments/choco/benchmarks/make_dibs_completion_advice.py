"""One batched DiBS encoding yields preferred digits for every Sudoku cell."""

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

from experiments.choco.constraint_diffusion.branch_model import BranchTraceModel
from experiments.choco.constraint_diffusion.train_completion_cache import make_completion_head
from experiments.choco.constraint_diffusion.run_integrated_batch import read_exact, RECORD_BYTES

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'experiments/choco/results/unified_search_db_20261027'
CHECKPOINT = BASE / 'medium_search_high_student/best.pt'
HEAD = ROOT / 'experiments/choco/results/forum1905_test_comparison_20261027/completion_cache_20261027/training/best.pt'


def simple_domains(puzzles: list[str]) -> tuple[np.ndarray, np.ndarray]:
    raw = np.frombuffer(''.join(puzzles).encode('ascii'), dtype=np.uint8)
    grids = (raw.reshape(len(puzzles), 81) - 48).astype(np.int64)
    row = np.repeat(np.arange(9), 9)
    col = np.tile(np.arange(9), 9)
    box = 3 * (row // 3) + col // 3
    units = np.asarray(
        [tuple(range(9*r, 9*r+9)) for r in range(9)] +
        [tuple(9*r+c for r in range(9)) for c in range(9)] +
        [tuple(9*(3*br+dr)+3*bc+dc for dr in range(3) for dc in range(3))
         for br in range(3) for bc in range(3)], dtype=np.intp)
    bits = np.where(grids != 0, 1 << grids, 0).astype(np.uint16)
    occupied = np.bitwise_or.reduce(bits[:, units], axis=2)
    union = occupied[:, row] | occupied[:, 9 + col] | occupied[:, 18 + box]
    value_bits = 1 << np.arange(1, 10)
    legal = (union[:, :, None] & value_bits) == 0
    fixed = grids[:, :, None] == np.arange(1, 10)
    domains = np.where(grids[:, :, None] != 0, fixed, legal).astype(np.uint8)
    return grids, domains


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda:7')
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--choco-root', action='store_true',
                   help='Use exact Choco AC root domains instead of clue-elimination domains')
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    entries = [line.split('\t') for line in args.input.read_text().splitlines()]
    classes = (dependencies() / 'choco')
    jdk = java_tool('java').parent
    jar = classes / 'choco.jar'
    if args.choco_root:
        source = ROOT / 'experiments/choco/benchmarks/ChocoRootFeatureDump.java'
        target = classes / 'ChocoRootFeatureDump.class'
        if not target.exists() or target.stat().st_mtime_ns < source.stat().st_mtime_ns:
            subprocess.run([str(jdk / 'javac'), '-cp', str(jar), '-d', str(classes),
                            str(source)], check=True)
    device = torch.device(args.device)
    checkpoint = torch.load(CHECKPOINT, map_location=device, weights_only=False)
    model = BranchTraceModel(**checkpoint.get('architecture', {})).to(device).eval()
    model.load_state_dict(checkpoint['model'])
    head = make_completion_head().to(device).eval()
    head.load_state_dict(torch.load(HEAD, map_location=device, weights_only=False)['head'])
    with torch.no_grad():
        z = torch.zeros((min(args.batch_size, 128), 81), dtype=torch.long, device=device)
        model.encode_candidates(z, torch.ones((*z.shape, 9), dtype=torch.uint8, device=device))
        if device.type == 'cuda': torch.cuda.synchronize(device)
    started = time.perf_counter()
    model_ms = 0.0
    root_ms = 0.0
    correct = total = 0
    advice = []
    root_records = None
    if args.choco_root:
        tick = time.perf_counter()
        result = subprocess.run([str(jdk / 'java'), '-Xmx8g', '-cp', f'{classes}:{jar}',
                                 'ChocoRootFeatureDump', str(args.input)],
                                stdout=subprocess.PIPE, check=True)
        root_ms = 1000 * (time.perf_counter() - tick)
        raw = memoryview(result.stdout)
        pos = 0
        root_records = []
        for _ in entries:
            if struct.unpack_from('>I', raw, pos)[0] != 1: raise ValueError('Root dump count')
            pos += 4
            root_records.append(bytes(raw[pos:pos + RECORD_BYTES]))
            pos += RECORD_BYTES
        if struct.unpack_from('>I', raw, pos)[0] != 0: raise ValueError('Root dump terminator')
    with torch.no_grad():
        for offset in range(0, len(entries), args.batch_size):
            block = entries[offset:offset + args.batch_size]
            puzzle = [row[0] for row in block]
            if root_records is None:
                grid, domains = simple_domains(puzzle)
            else:
                records = root_records[offset:offset + len(block)]
                grid = np.array([[int(chr(v)) for v in r[81:162]] for r in records],
                                dtype=np.int64)
                masks = np.array([[int.from_bytes(r[162+2*i:164+2*i], 'big')
                                   for i in range(81)] for r in records], dtype=np.uint16)
                domains = ((masks[:, :, None] >> np.arange(1, 10)) & 1).astype(np.uint8)
            tick = time.perf_counter()
            g = torch.from_numpy(grid).to(device)
            d = torch.from_numpy(domains).to(device)
            c = g.ne(0)
            scores = head(model.encode_candidates(g, d, c)).squeeze(-1)
            scores = scores.masked_fill(~d.bool(), -1e4)
            predicted = (scores.argmax(-1) + 1).cpu().numpy()
            model_ms += 1000 * (time.perf_counter() - tick)
            for row, values in zip(block, predicted):
                recommendation = ''.join(str(x) for x in values)
                advice.append(row[0] + '\t' + recommendation)
                for i, clue in enumerate(row[0]):
                    if clue == '0':
                        correct += int(recommendation[i] == row[1][i])
                        total += 1
    args.output.write_text('\n'.join(advice) + '\n')
    report = {'puzzles': len(entries), 'model_ms': round(model_ms, 3),
              'root_capture_ms': round(root_ms, 3),
              'work_ms': round(1000 * (time.perf_counter() - started), 3),
              'blank_accuracy': correct / total, 'blank_cells': total,
              'scope': ('Choco AC root domains' if args.choco_root else
                        'raw clues plus clue-elimination domains') + '; model and head warm'}
    args.output.with_suffix('.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__': main()
