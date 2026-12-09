"""Balanced, matched native/DiBS full-set runs for seven CSP solvers.

This is the formal Table 1 runner. Each solver's native and guided rows use the
same adapter and source build. Model loading and warmup precede the timed
interval; advice generation, materialization, transfer, and solving are counted.
"""

from __future__ import annotations

from experiments.repro_paths import dependencies, java_tool
import argparse
import datetime
import json
import math
import os
import re
import statistics
import subprocess
from pathlib import Path

from . import bench_java_solvers as java
from .table1_runtime import (
    CHECKPOINT, PREGATE, PYTHON, ROOT, assert_gpu_idle, gpu_uuid,
    run_native_choco, sha256,
)
from .table1_gecode import compile_worker, run_gecode

BASE = ROOT / 'experiments/choco/results/unified_search_db_20261027'
INPUT = java.TEST
JAVA = java_tool('java')
JAVAC = JAVA.with_name('javac')
ACE_JAR = (dependencies() / 'ace/ACE-2.6.jar')
ACE_CLASSES = (dependencies() / 'ace/classes')
ACE_ROOT_CELLS = BASE / 'other_solver_full_gpu0_20261101/ace_root_cells.txt'
XCSP = java.BASE / 'solver_landscape/xcsp3'
PAIRS = ('gecode', 'choco', 'jacop', 'choco_lcg', 'ace', 'ortools', 'chuffed')
METHODS = PAIRS + tuple(name + '_dibs' for name in PAIRS)
ORDERS = tuple(tuple(METHODS[(i + shift) % len(METHODS)]
                     for i in range(len(METHODS)))
               for shift in range(len(METHODS)))
ORDERS += tuple(tuple(reversed(order)) for order in ORDERS)


def invoke(command: list[str], log: Path) -> None:
    with log.open('w') as handle:
        subprocess.run(command, cwd=ROOT, stdout=handle,
                       stderr=subprocess.STDOUT, check=True)


def prepare(output: Path) -> None:
    compile_worker()
    ACE_CLASSES.mkdir(parents=True, exist_ok=True)
    source = ROOT / 'experiments/choco/benchmarks/ACEBatchResidentSudoku.java'
    target = ACE_CLASSES / 'ACEBatchResidentSudoku.class'
    if not target.exists() or target.stat().st_mtime_ns < source.stat().st_mtime_ns:
        subprocess.run([str(JAVAC), '-cp', str(ACE_JAR), '-d', str(ACE_CLASSES),
                        str(source)], cwd=ROOT, check=True)
    output.mkdir(parents=True, exist_ok=True)
    control = output / 'ace_control.tsv'
    if not control.exists():
        control.write_text('-1\t0\n' * 1500)
    if len(ACE_ROOT_CELLS.read_text().splitlines()) != 1500:
        raise ValueError('ACE root-cell file incomplete')


def one(name: str, folder: Path, gpu: int, uuid: str, output: Path,
        *, checkpoint: Path = CHECKPOINT, batch_size: int | None = None,
        gate: bool | None = None, cpu_cores: str = '42-45,94-97') -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    guided = name.endswith('_dibs')
    solver = name.removesuffix('_dibs')
    if guided:
        assert_gpu_idle(uuid)
    if solver == 'gecode':
        result = run_gecode('gecode_dibs' if guided else 'gecode', folder, gpu, uuid,
                            cpu_cores=cpu_cores)
        return {**result, 'solver': name}
    if solver == 'choco':
        if guided:
            command = [str(PYTHON), '-m',
                       'experiments.choco.constraint_diffusion.run_integrated_batch',
                       '--input', str(INPUT), '--checkpoint', str(checkpoint),
                       '--output', str(folder), '--batch-size', str(batch_size or 128),
                       '--device', f'cuda:{gpu}', '--pregate', str(PREGATE)]
            invoke(command, folder / 'launcher.log')
            record = json.loads((folder / 'report.json').read_text())
            return {'solver': name, 'puzzles': record['puzzles'],
                    'work_ms': record['first_puzzle_to_last_solution_ms'],
                    'nodes': record['nodes'], 'backtracks': record['backtracks'],
                    'queries': record['queries']}
        result = run_native_choco('choco', folder)
        return {**result, 'solver': name}
    if solver == 'jacop':
        method = 'root_model' if guided else 'native'
        command = [str(PYTHON), '-m', 'experiments.choco.benchmarks.try_jacop_dibs',
                   '--input', str(INPUT), '--output', str(folder),
                   '--classes', str(output / 'jacop_classes'),
                   '--device', f'cuda:{gpu}', '--batch-size', str(batch_size or 128),
                   '--checkpoint', str(checkpoint),
                   '--cpu-cores', cpu_cores, '--repeats', '1',
                   '--methods', method]
        if gate:
            command += ['--pregate-threshold', '0.4']
        invoke(command, folder / 'launcher.log')
        record, = json.loads((folder / 'report.json').read_text())
        if record['method'] != method or (guided and record['root_matches'] != 1500):
            raise ValueError('JaCoP root mismatch')
        return {'solver': name, 'puzzles': record['puzzles'],
                'work_ms': record['work_ms'], 'nodes': record['nodes'],
                'backtracks': record['backtracks'], 'queries': record['queries']}
    if solver == 'choco_lcg':
        if not guided:
            result = run_native_choco('choco_lcg', folder)
            return {**result, 'solver': name}
        command = [str(PYTHON), '-m',
                   'experiments.choco.constraint_diffusion.run_integrated_batch',
                   '--input', str(INPUT), '--checkpoint', str(checkpoint),
                   '--output', str(folder),
                   '--batch-size', str(batch_size or 256), '--device', f'cuda:{gpu}',
                   '--worker-class', 'ChocoLCGBatchRoot']
        if gate is not False:
            command += ['--pregate', str(PREGATE)]
        invoke(command, folder / 'launcher.log')
        record = json.loads((folder / 'report.json').read_text())
        return {'solver': name, 'puzzles': record['puzzles'],
                'work_ms': record['first_puzzle_to_last_solution_ms'],
                'nodes': record.get('nodes'), 'queries': record.get('queries')}
    if solver == 'ace':
        advice = output / 'ace_control.tsv'
        advice_ms = 0.0
        if guided:
            advice = folder / 'advice.tsv'
            command = [str(PYTHON), '-m', 'experiments.choco.benchmarks.make_root_q_advice',
                       '--input', str(INPUT), '--cells', str(ACE_ROOT_CELLS),
                       '--output', str(advice), '--device', f'cuda:{gpu}',
                       '--batch-size', str(batch_size or 128), '--checkpoint', str(checkpoint)]
            if gate:
                command += ['--pregate-threshold', '0.4']
            invoke(command, folder / 'advice.log')
            advice_ms = json.loads(advice.with_suffix('.json').read_text())['work_ms']
        classpath = f'{ACE_CLASSES}:{ACE_JAR}'
        with (folder / 'stdout.log').open('w') as stdout, \
             (folder / 'stderr.log').open('w') as stderr:
            subprocess.run([str(JAVA), '-Xmx8g', '-cp', classpath,
                            'ACEBatchResidentSudoku', str(INPUT), str(XCSP),
                            str(advice), '1500'], cwd=ROOT,
                           stdout=stdout, stderr=stderr, check=True)
        errors = (folder / 'stderr.log').read_text()
        match = re.search(r'^ACE_WORK,1500,([0-9.]+)$', errors, re.M)
        stats = [tuple(map(int, values)) for values in re.findall(
            r'^ACE_STATS,(\d+),(\d+),(\d+),(\d+),(\d+)$', errors, re.M)]
        if not match or len(stats) != 1500 or any(row[0] != i for i, row in enumerate(stats)):
            raise ValueError('ACE incomplete counters')
        solutions = [re.sub(r'\s+', '', value) for value in re.findall(
            r'<values>\s*([1-9\s]+?)\s*</values>',
            (folder / 'stdout.log').read_text())]
        expected = [line.split('\t')[1] for line in INPUT.read_text().splitlines()]
        if solutions != expected:
            raise ValueError('ACE wrong or missing solution')
        if guided:
            used = sum(int(value) for value in re.findall(
                r'^ACE_DIBS,\d+,1,(\d+),-?\d+$', errors, re.M))
            if used < (0 if gate else 1490):
                raise ValueError(f'ACE advice used only {used}/1500 times')
        else:
            used = 0
        return {'solver': name, 'puzzles': 1500,
                'work_ms': round(float(match[1]) + advice_ms, 3),
                'solve_ms': float(match[1]), 'advice_ms': advice_ms,
                'nodes': sum(row[1] for row in stats),
                'backtracks': sum(row[3] for row in stats), 'used': used}
    if solver in ('ortools', 'chuffed'):
        advice = folder / 'advice.jsonl'
        advice_ms = 0.0
        if guided:
            command = [str(PYTHON), '-m', 'experiments.choco.benchmarks.make_multi_q_advice',
                       '--input', str(INPUT), '--output', str(advice),
                       '--device', f'cuda:{gpu}', '--batch-size', str(batch_size or 128),
                       '--checkpoint', str(checkpoint), '--candidate-cells', '2']
            if gate is not False:
                command += ['--pregate-threshold', '0.4']
            invoke(command, folder / 'advice.log')
            advice_ms = json.loads(advice.with_suffix('.json').read_text())['work_ms']
        if solver == 'ortools':
            path = folder / 'result.csv'
            command = [str(PYTHON), '-m', 'experiments.choco.benchmarks.bench_ortools_dibs',
                       '--input', str(INPUT), '--output', str(path)]
            if guided:
                command += ['--multi-advice', str(advice), '--top-k', '2', '--hint-search']
            invoke(command, folder / 'launcher.log')
            record = json.loads(path.with_suffix('.json').read_text())
            return {'solver': name, 'puzzles': record['puzzles'],
                    'work_ms': round(record['work_ms'] + advice_ms, 3),
                    'solve_ms': record['work_ms'], 'advice_ms': advice_ms,
                    'branches': record['branches'], 'backtracks': record['backtracks'],
                    'conflicts': record['conflicts'], 'hints': record['hinted']}
        path = folder / 'result'
        command = [str(PYTHON), '-m', 'experiments.choco.benchmarks.bench_chuffed_multi',
                   '--input', str(INPUT), '--output', str(path)]
        if guided:
            command += ['--multi-advice', str(advice), '--top-k', '2']
        invoke(command, folder / 'launcher.log')
        record = json.loads((path / 'report.json').read_text())
        return {'solver': name, 'puzzles': record['puzzles'],
                'work_ms': round(record['prep_and_work_ms'] + advice_ms, 3),
                'solve_ms': record['work_ms'], 'prep_ms': record['prep_ms'],
                'advice_ms': advice_ms, 'hints': record['hints']}
    raise ValueError(name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=140)
    parser.add_argument('--gpu', type=int, default=1)
    parser.add_argument('--formal-batch-size', type=int, default=128)
    parser.add_argument('--cpu-cores', default='42-45,94-97')
    parser.add_argument('--methods', nargs='+', choices=METHODS)
    args = parser.parse_args()
    if args.repeats != 140 and args.repeats != 1:
        parser.error('Use one smoke round or 140 balanced rounds')
    if args.repeats == 140 and args.methods:
        parser.error('The 140-round run must include every method')
    expected_affinity = set()
    for part in args.cpu_cores.split(','):
        if '-' in part:
            lo, hi = map(int, part.split('-', 1))
            expected_affinity.update(range(lo, hi + 1))
        else:
            expected_affinity.add(int(part))
    if os.sched_getaffinity(0) != expected_affinity:
        raise RuntimeError(f'Expected CPU affinity {sorted(expected_affinity)}')
    uuid = gpu_uuid(args.gpu)
    assert_gpu_idle(uuid)
    prepare(args.output)
    methods = tuple(args.methods) if args.methods else METHODS
    protocol = {
        'started_at': datetime.datetime.now().astimezone().isoformat(),
        'methods': methods, 'rounds': args.repeats,
        'cpu_affinity': sorted(expected_affinity), 'gpu': args.gpu, 'gpu_uuid': uuid,
        'dataset_sha256': sha256(INPUT), 'checkpoint_sha256': sha256(CHECKPOINT),
        'pregate_sha256': sha256(PREGATE), 'ace_jar_sha256': sha256(ACE_JAR),
        'ace_root_cells_sha256': sha256(ACE_ROOT_CELLS),
        'boundary': 'first puzzle to final solution; per-run advice generation and materialization included',
        'formal_batch_size_choco_lcg': args.formal_batch_size,
        'policy': {'jacop': 'all live roots', 'choco_lcg': 'Choco pregate 0.4',
                   'ace': 'ACE root cell, clue-elimination model input, all puzzles',
                   'ortools': 'pregate 0.4, two ranked hints, HINT_SEARCH',
                   'chuffed': 'pregate 0.4, two ranked warm-start hints'},
        'orders': ORDERS,
    }
    protocol_path = args.output / 'protocol.json'
    if protocol_path.exists():
        old = json.loads(protocol_path.read_text())
        for key in ('methods', 'rounds', 'cpu_affinity', 'gpu_uuid',
                    'formal_batch_size_choco_lcg',
                    'dataset_sha256', 'checkpoint_sha256', 'ace_jar_sha256'):
            if old[key] != json.loads(json.dumps(protocol[key])):
                raise ValueError(f'Cannot resume: {key} changed')
    else:
        protocol_path.write_text(json.dumps(protocol, indent=2) + '\n')
    records = []
    for rep in range(args.repeats):
        for name in ORDERS[rep % len(ORDERS)]:
            if name not in methods:
                continue
            folder = args.output / f'rep{rep:03d}' / name
            report_path = folder / 'report_matched.json'
            if report_path.exists():
                report = json.loads(report_path.read_text())
            else:
                report = one(name, folder, args.gpu, uuid, args.output,
                             batch_size=args.formal_batch_size
                             if name in ('choco_dibs', 'choco_lcg_dibs') else None,
                             cpu_cores=args.cpu_cores)
                if report['puzzles'] != 1500 or report['work_ms'] <= 0:
                    raise ValueError(f'{name}: incomplete report')
                report_path.write_text(json.dumps(report, indent=2) + '\n')
            row = {'round': rep, 'solver': name, 'work_ms': report['work_ms']}
            for key in ('nodes', 'backtracks', 'branches'):
                if key in report and report[key] is not None:
                    row[key] = report[key]
            records.append(row)
            print(json.dumps(row), flush=True)
            (args.output / 'progress.json').write_text(json.dumps({
                'completed_records': len(records),
                'completed_rounds': len(records) // len(methods),
                'last_round': rep, 'last_solver': name,
            }, indent=2) + '\n')
    summary = {}
    for name in methods:
        times = [row['work_ms'] for row in records if row['solver'] == name]
        summary[name] = {'repeats': len(times), 'mean_ms': statistics.mean(times),
                         'median_ms': statistics.median(times),
                         'p95_ms': sorted(times)[math.ceil(.95 * len(times)) - 1],
                         'sample_sd_ms': statistics.stdev(times) if len(times) > 1 else 0}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (args.output / 'ALL_COMPLETE').write_text('complete\n')


if __name__ == '__main__':
    main()
