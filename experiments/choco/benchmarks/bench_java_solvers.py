"""Run Choco, JaCoP, and ACE on all 1,500 locked test puzzles."""

from __future__ import annotations

from experiments.repro_paths import dependencies, java_tool
import argparse
import csv
import json
import re
import statistics
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CHOCO = ROOT / 'experiments/choco'
BASE = CHOCO / 'results/forum1905_test_comparison_20261027'
OUT = BASE / 'solver_landscape'
CACHE = (dependencies() / 'choco')
EXTRA = (dependencies() / 'solvers')
JDK = java_tool('java').parent
TEST = BASE / 'test_input.tsv'


def run_choco():
    subprocess.run([str(JDK / 'javac'), '-cp', str(CACHE / 'choco.jar'), '-d', str(CACHE),
                    str(CHOCO / 'ChocoSudoku.java')], check=True)
    with (OUT / 'choco.csv').open('w') as stdout, (OUT / 'choco.stderr.log').open('w') as stderr:
        started = time.perf_counter()
        subprocess.run([str(JDK / 'java'), '-Xmx8g', '-cp', f'{CACHE}:{CACHE / "choco.jar"}',
                        'ChocoSudoku', str(CHOCO / 'datasets/forum1905_fixed_20261023/test.txt'),
                        'domwdeg'], cwd=ROOT, stdout=stdout, stderr=stderr, check=True)
        outer_ms = 1000 * (time.perf_counter() - started)
    rows = list(csv.DictReader((OUT / 'choco.csv').open(newline='')))
    expected = [line.split('\t')[1] for line in TEST.read_text().splitlines()]
    assert len(rows) == len(expected) == 1500
    assert all(row['valid'] == 'true' and row['solution'] == expected[i]
               for i, row in enumerate(rows))
    assert sum(int(row['nodes']) for row in rows) == 63443
    line = (OUT / 'choco.stderr.log').read_text().strip()
    assert line.startswith('WORK_MS,')
    return {'solver': 'Choco 6.0.2 (existing DiBS baseline)', 'puzzles': 1500,
            'work_ms': float(line.split(',')[1]), 'process_wall_ms': round(outer_ms, 3),
            'solve_sum_ms': round(sum(float(row['solve_ms']) for row in rows), 3),
            'nodes': 63443}


def run_choco4():
    jar = CACHE / 'choco4.jar'
    classes = EXTRA / 'choco4_classes'
    classes.mkdir(exist_ok=True)
    subprocess.run([str(JDK / 'javac'), '-cp', str(jar), '-d', str(classes),
                    str(CHOCO / 'ChocoSudoku.java')], check=True)
    with (OUT / 'choco4.csv').open('w') as stdout, (OUT / 'choco4.stderr.log').open('w') as stderr:
        started = time.perf_counter()
        subprocess.run([str(JDK / 'java'), '-Xmx8g', '-cp', f'{classes}:{jar}',
                        'ChocoSudoku', str(CHOCO / 'datasets/forum1905_fixed_20261023/test.txt'),
                        'domwdeg'], cwd=ROOT, stdout=stdout, stderr=stderr, check=True)
        outer_ms = 1000 * (time.perf_counter() - started)
    rows = list(csv.DictReader((OUT / 'choco4.csv').open(newline='')))
    assert len(rows) == 1500 and all(row['valid'] == 'true' for row in rows)
    line = (OUT / 'choco4.stderr.log').read_text().strip()
    assert line.startswith('WORK_MS,')
    return {'solver': 'Choco 4.10.18', 'puzzles': 1500,
            'work_ms': float(line.split(',')[1]), 'process_wall_ms': round(outer_ms, 3),
            'solve_sum_ms': round(sum(float(row['solve_ms']) for row in rows), 3),
            'nodes': sum(int(row['nodes']) for row in rows)}


def run_choco_lcg():
    jar = CACHE / 'choco.jar'
    subprocess.run([str(JDK / 'javac'), '-cp', str(jar), '-d', str(EXTRA),
                    str(CHOCO / 'benchmarks/ChocoLCGSudoku.java')], check=True)
    started = time.perf_counter()
    result = subprocess.run([str(JDK / 'java'), '-Xmx8g', '-cp', f'{EXTRA}:{jar}',
                             'ChocoLCGSudoku', str(TEST), str(OUT / 'choco_lcg.csv')], cwd=ROOT,
                            capture_output=True, text=True, check=True)
    outer_ms = 1000 * (time.perf_counter() - started)
    report = json.loads(result.stdout)
    assert report['puzzles'] == 1500
    return {'solver': 'Choco 6.0.2 LCG', **report, 'process_wall_ms': round(outer_ms, 3)}


def run_jacop():
    jar = EXTRA / 'jacop-4.7.0.jar'
    subprocess.run([str(JDK / 'javac'), '-cp', str(jar), '-d', str(EXTRA),
                    str(CHOCO / 'benchmarks/JaCoPSudoku.java')], check=True)
    started = time.perf_counter()
    result = subprocess.run([str(JDK / 'java'), '-Xmx8g', '-cp', f'{EXTRA}:{jar}',
                             'JaCoPSudoku', str(TEST), str(OUT / 'jacop.csv')], cwd=ROOT,
                            capture_output=True, text=True, check=True)
    outer_ms = 1000 * (time.perf_counter() - started)
    report = json.loads(result.stdout)
    assert report['puzzles'] == 1500
    return {'solver': 'JaCoP 4.7.0', **report, 'process_wall_ms': round(outer_ms, 3)}


def run_ace():
    jar = EXTRA / 'pydeps/pycsp3/solvers/ace/ACE-2.6.jar'
    subprocess.run([str(JDK / 'javac'), '-cp', str(jar), '-d', str(EXTRA),
                    str(CHOCO / 'benchmarks/ACEBatchSudoku.java')], check=True)
    command = [str(JDK / 'java'), '-Xmx8g', '-cp', f'{EXTRA}:{jar}',
               'ACEBatchSudoku', str(TEST), str(OUT / 'xcsp3')]
    started = time.perf_counter()
    with (OUT / 'ace.stdout.log').open('w') as stdout, (OUT / 'ace.stderr.log').open('w') as stderr:
        subprocess.run(command, cwd=ROOT, stdout=stdout, stderr=stderr, check=True)
    outer_ms = 1000 * (time.perf_counter() - started)
    output = (OUT / 'ace.stdout.log').read_text()
    solutions = re.findall(r'<values>\s*([1-9\s]+?)\s*</values>', output)
    expected = [line.split('\t')[1] for line in TEST.read_text().splitlines()]
    assert len(solutions) == len(expected) == 1500
    for i, (actual, target) in enumerate(zip(solutions, expected)):
        if re.sub(r'\s+', '', actual) != target:
            raise ValueError(f'ACE wrong answer at {i}')
    wck = [float(value) for value in re.findall(r'(?m)^d WCK SOL 1\s+([0-9.]+)', output)]
    assert len(wck) == 1500
    wrong = [int(value) for value in re.findall(r'(?m)^d WRONG DECISIONS\s+(\d+)', output)]
    sections = output.split('ACE v2.6')[1:]
    assert len(sections) == len(wrong) == 1500
    failures = []
    for i, section in enumerate(sections):
        solved_run = re.search(r'(?m)^\s*run\d+[^\n]*\bsols:1\s*$', section)
        if solved_run is None:
            raise ValueError(f'ACE missing final solved run at {i}')
        match = re.search(r'\bfails:(\d+)', solved_run.group())
        failures.append(int(match.group(1)) if match else 0)
    errors = (OUT / 'ace.stderr.log').read_text()
    stats = [tuple(map(int, match)) for match in re.findall(
        r'(?m)^ACE_STATS,(\d+),(\d+),(\d+),(\d+),(\d+)$', errors)]
    if len(stats) != 1500 or any(row[0] != i for i, row in enumerate(stats)):
        raise ValueError('Missing or reordered ACE internal counters')
    if any(row[4] != wrong[i] for i, row in enumerate(stats)):
        raise ValueError('ACE internal and text wrong-decision counts differ')
    calls = [float(value) for value in re.findall(r'ACE_CALL,\d+,([0-9.]+)', errors)]
    work = re.findall(r'ACE_WORK,1500,([0-9.]+)', errors)
    assert len(calls) == 1500 and len(work) == 1
    with (OUT / 'ace.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['id', 'valid', 'time_ms', 'nodes', 'decisions',
                         'backtracks', 'failures', 'wrong_decisions', 'solver_wck_ms'])
        for i in range(1500):
            writer.writerow([i, 1, calls[i], stats[i][1], stats[i][2],
                             stats[i][3], failures[i], wrong[i],
                             round(1000 * wck[i], 3)])
    return {'solver': 'ACE 2.6', 'puzzles': 1500, 'work_ms': float(work[0]),
            'process_wall_ms': round(outer_ms, 3), 'call_sum_ms': round(sum(calls), 3),
            'solver_wck_sum_ms': round(1000 * sum(wck), 3),
            'solver_wck_median_ms': round(1000 * statistics.median(wck), 3)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--solver', choices=('choco', 'choco4', 'choco_lcg', 'jacop', 'ace'))
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in (args.solver,) if args.solver else ('choco', 'choco4', 'choco_lcg', 'jacop', 'ace'):
        report = {'choco': run_choco, 'choco4': run_choco4,
                  'choco_lcg': run_choco_lcg,
                  'jacop': run_jacop, 'ace': run_ace}[name]()
        (OUT / f'{name}.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
