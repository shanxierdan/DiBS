"""Run batched GPU root guidance without rebuilding or restarting Choco."""

from __future__ import annotations

from experiments.repro_paths import dependencies, java_tool
import argparse
import csv
import json
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from .branch_model import BranchTraceModel, local_domains
from .train_completion_cache import make_completion_head

ROOT = Path(__file__).resolve().parents[3]
CHOCO = Path(__file__).resolve().parents[1]
CACHE = (dependencies() / 'choco')
RECORD_BYTES = 81 + 81 + 81 * 2 + 1


def read_exact(stream, size):
    chunks = bytearray()
    while len(chunks) < size:
        piece = stream.read(size - len(chunks))
        if not piece:
            raise EOFError(f'Java worker closed with {len(chunks)}/{size} bytes')
        chunks.extend(piece)
    return bytes(chunks)


def decode_batch(payload: bytes, count: int):
    raw = np.frombuffer(payload, dtype=np.uint8).reshape(count, RECORD_BYTES)
    puzzle = raw[:, :81].astype(np.int64) - 48
    grid = raw[:, 81:162].astype(np.int64) - 48
    masks = (raw[:, 162:324:2].astype(np.uint16) << 8) \
        | raw[:, 163:324:2].astype(np.uint16)
    domains = ((masks[:, :, None] >> np.arange(1, 10)) & 1).astype(np.uint8)
    cells = raw[:, 324].astype(np.int8).astype(np.int64)
    if np.any(cells < 0):
        raise ValueError('Solved-at-root puzzles require a separate fast path')
    legal_at_cell = domains[np.arange(count), cells]
    sizes = legal_at_cell.sum(1).astype(np.int64)
    if np.any(sizes < 2):
        raise ValueError('Non-branch root variable')
    valid = np.arange(9)[None, :] < sizes[:, None]
    row, digit = np.nonzero(legal_at_cell)
    position = np.arange(len(row)) - np.repeat(np.cumsum(sizes) - sizes, sizes)
    digits = np.zeros((count, 9), dtype=np.int64)
    digits[row, position] = digit + 1
    digits = np.where(valid, digits, digits[:, :1])
    return puzzle, grid, domains, cells, digits, valid


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--denoising-steps', type=int, choices=range(1, 9), default=1)
    p.add_argument('--device', default='cuda:3')
    gate_group = p.add_mutually_exclusive_group()
    gate_group.add_argument('--gate', type=Path)
    gate_group.add_argument('--pregate', type=Path,
                            help='Puzzle-only gate before Choco root propagation')
    p.add_argument('--rank-values', action='store_true',
                   help='Send the full root-value ranking from the same model call')
    p.add_argument('--completion-head', type=Path,
                   help='Send cached value orders for all 81 cells from the same encoding')
    p.add_argument('--worker-class', choices=('ChocoBatchRoot', 'ChocoLCGBatchRoot'),
                   default='ChocoBatchRoot')
    p.add_argument('--control-min', action='store_true',
                   help='Use the same root capture and batching path but return the minimum legal digit')
    args = p.parse_args()
    if args.rank_values and args.completion_head:
        p.error('--rank-values and --completion-head are separate policy experiments')
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    load_start = time.perf_counter()
    model = None
    if not args.control_min:
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model = BranchTraceModel(**checkpoint.get('architecture', {})).to(device).eval()
        model.load_state_dict(checkpoint['model'])
    completion_head = None
    if args.completion_head:
        completion_head = make_completion_head().to(device).eval()
        completion_head.load_state_dict(torch.load(args.completion_head,
                                                   map_location=device,
                                                   weights_only=False)['head'])
    load_ms = 1000 * (time.perf_counter() - load_start)
    with torch.no_grad():
      if model is not None:
        warm = torch.zeros((min(args.batch_size, 128), 81), dtype=torch.long, device=device)
        warm_domains = torch.ones((len(warm), 81, 9), dtype=torch.uint8, device=device)
        warm_cell = torch.zeros(len(warm), dtype=torch.long, device=device)
        warm_digits = torch.ones((len(warm), 2), dtype=torch.long, device=device)
        if completion_head is None:
            model.score(warm, warm_domains, warm_cell, warm_digits)
        else:
            model.score_with_completion(warm, warm_domains, warm_cell,
                                        warm_digits, completion_head)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
    jdk = java_tool('java').parent
    jar = CACHE / 'choco.jar'
    source = (CHOCO / 'ChocoBatchRoot.java' if args.worker_class == 'ChocoBatchRoot'
              else CHOCO / 'benchmarks/ChocoLCGBatchRoot.java')
    compiled = CACHE / f'{args.worker_class}.class'
    if not compiled.exists() or compiled.stat().st_mtime_ns < source.stat().st_mtime_ns:
        subprocess.run([str(jdk / 'javac'), '-cp', str(jar), '-d', str(CACHE),
                        str(source)], check=True)
    result_path = args.output / 'results.csv'
    stderr_path = args.output / 'worker.stderr.log'
    total_start = time.perf_counter()
    inference_ms = 0.0
    decode_ms = 0.0
    model_ms = 0.0
    reply_ms = 0.0
    batches = 0
    puzzles = 0
    with stderr_path.open('w') as errors:
        command = [str(jdk / 'java'), '-Xmx8g', '-cp',
                                   f'{CACHE}:{jar}', args.worker_class,
                                   str(args.input), str(result_path), str(args.batch_size)]
        if args.gate is not None:
            command.append(str(args.gate))
        if args.pregate is not None:
            command.append('pre:' + str(args.pregate))
        if args.rank_values:
            command.append('rank')
        if completion_head is not None:
            command.append('cache')
        worker = subprocess.Popen(command,
                                  cwd=ROOT, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=errors, bufsize=0)
        try:
            assert worker.stdout is not None and worker.stdin is not None
            with torch.no_grad():
                while True:
                    count = struct.unpack('>I', read_exact(worker.stdout, 4))[0]
                    if count == 0:
                        break
                    if count > args.batch_size:
                        raise ValueError('Worker exceeded batch size')
                    data = read_exact(worker.stdout, count * RECORD_BYTES)
                    decode_start = time.perf_counter()
                    puzzle, grid, domains, cells, digits, valid = decode_batch(data, count)
                    decode_ms += 1000 * (time.perf_counter() - decode_start)
                    if np.any(cells < 0):
                        raise ValueError('Solved-at-root puzzles require a separate fast path')
                    k = int(valid.sum(1).max())
                    query_start = time.perf_counter()
                    g = torch.from_numpy(grid).to(device)
                    d = torch.from_numpy(domains).to(device)
                    if model is not None and checkpoint.get('input_domains', 'exact') == 'local':
                        d = local_domains(g)
                    c = torch.from_numpy(cells).to(device)
                    a = torch.from_numpy(digits[:, :k]).to(device)
                    clue = torch.from_numpy(puzzle != 0).to(device)
                    if args.control_min:
                        scores = None
                        completion = None
                    elif completion_head is None:
                        cost, _ = model.score(g, d, c, a, args.denoising_steps, clue)
                        completion = None
                    else:
                        cost, completion = model.score_with_completion(
                            g, d, c, a, completion_head, clue)
                    if not args.control_min:
                        scores = cost.cpu().numpy()
                    if completion is not None:
                        completion_scores = completion.masked_fill(~d.bool(), -1e4).cpu().numpy()
                    model_end = time.perf_counter()
                    if not args.control_min:
                        scores[:, :k][~valid[:, :k]] = np.inf
                    if args.control_min:
                        reply = digits[:, 0].astype(np.uint8)
                    elif args.rank_values:
                        ranked = np.take_along_axis(digits[:, :k],
                                                    scores[:, :k].argsort(1), 1)
                        reply = np.zeros((count, 9), dtype=np.uint8)
                        reply[:, :k] = ranked
                    else:
                        reply = digits[np.arange(count), scores.argmin(1)].astype(np.uint8)
                    if completion is not None:
                        all_orders = (np.argsort(-completion_scores, axis=-1) + 1).astype(np.uint8)
                        reply = np.concatenate((reply[:, None],
                                                all_orders.reshape(count, 729)), axis=1)
                    worker.stdin.write(reply.tobytes())
                    worker.stdin.flush()
                    reply_end = time.perf_counter()
                    model_ms += 1000 * (model_end - query_start)
                    reply_ms += 1000 * (reply_end - model_end)
                    inference_ms += 1000 * (reply_end - query_start)
                    batches += 1
                    puzzles += count
            worker.stdin.close()
            code = worker.wait(timeout=120)
            if code != 0:
                raise RuntimeError(f'Choco worker exited {code}; see {stderr_path}')
        finally:
            if worker.poll() is None:
                worker.kill()
                worker.wait()
    total_ms = 1000 * (time.perf_counter() - total_start)
    work_lines = [line for line in stderr_path.read_text().splitlines()
                  if line.startswith('WORK_MS,')]
    if len(work_lines) != 1:
        raise ValueError(f'Missing Java work interval in {stderr_path}')
    work_ms = float(work_lines[0].split(',')[1])
    phase_lines = [line for line in stderr_path.read_text().splitlines()
                   if line.startswith('PHASE_MS,')]
    phases = {}
    if len(phase_lines) == 1:
        phases = {key + '_ms': float(value) for key, value in
                  (field.split('=') for field in phase_lines[0].split(',')[1:])}
    with result_path.open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    if (sum(row['queried'] == '1' for row in rows) != puzzles
            or any(row['valid'] != '1' for row in rows)):
        raise ValueError('Incomplete or invalid Choco results')
    if any(not row.get('time_ms') or not row.get('decisions')
           or not row.get('backtracks') for row in rows):
        raise ValueError('Missing per-puzzle Experiment 1 metrics')
    report = {'puzzles': len(rows), 'queries': puzzles, 'batches': batches,
              'batch_size': args.batch_size,
              'nodes': sum(int(row['nodes']) for row in rows),
              'decisions': sum(int(row['decisions']) for row in rows),
              'backtracks': sum(int(row['backtracks']) for row in rows),
              'java_build_ms': round(sum(float(row['build_ms']) for row in rows), 3),
              'java_solve_ms': round(sum(float(row['solve_ms']) for row in rows), 3),
              'gpu_request_and_transfer_ms': round(inference_ms, 3),
              'python_decode_ms': round(decode_ms, 3),
              'python_model_and_transfer_ms': round(model_ms, 3),
              'python_reply_ms': round(reply_ms, 3),
              'java_phase_ms': phases,
              'rank_values': args.rank_values,
              'denoising_steps': args.denoising_steps,
              'completion_cache': completion_head is not None,
              'gate_type': 'pregate' if args.pregate else ('root' if args.gate else 'none'),
              'integrated_process_wall_ms': round(total_ms, 3),
              'first_puzzle_to_last_solution_ms': work_ms,
              'model_load_ms_excluded': round(load_ms, 3),
              'scope': 'one Choco model per puzzle, retained across one batched GPU request; warmed persistent model',
              'worker_class': args.worker_class}
    report['control_min'] = args.control_min
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
