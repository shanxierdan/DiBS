"""Matched native and DiBS Gecode worker for Table 1."""

from __future__ import annotations

from experiments.repro_paths import dependencies
import json
import subprocess
from pathlib import Path

from . import bench_java_solvers as java
from .table1_runtime import PYTHON, ROOT, assert_gpu_idle

SOURCE = ROOT / 'experiments/choco/benchmarks/GecodeBatchRoot.cpp'
BINARY = (dependencies() / 'gecode-batch-root')
GECO_SRC = (dependencies() / 'gecode-6.4.0')
GECO_BUILD = (dependencies() / 'gecode-build')


def compile_worker() -> None:
    command = ['g++', '-O3', '-DNDEBUG', '-std=c++17',
               f'-I{GECO_SRC}', f'-I{GECO_BUILD}', str(SOURCE),
               f'-L{GECO_BUILD}', f'-Wl,-rpath,{GECO_BUILD}',
               '-lgecodesearch', '-lgecodeint', '-lgecodekernel',
               '-lgecodesupport', '-o', str(BINARY)]
    subprocess.run(command, cwd=ROOT, check=True)


def run_gecode(name: str, folder: Path, gpu: int, gpu_id: str,
               cpu_cores: str = '42-45,94-97') -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    if name == 'gecode_dibs': assert_gpu_idle(gpu_id)
    method = 'native' if name == 'gecode' else 'root_model'
    command = [str(PYTHON), '-m', 'experiments.choco.benchmarks.try_gecode_dibs',
               '--input', str(java.TEST), '--output', str(folder),
               '--device', f'cuda:{gpu}', '--batch-size', '128',
               '--cpu-cores', cpu_cores, '--repeats', '1',
               '--methods', method]
    with (folder / 'launcher.log').open('w') as log:
        subprocess.run(command, cwd=ROOT, stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    records = json.loads((folder / 'report.json').read_text())
    if len(records) != 1 or records[0]['method'] != method:
        raise ValueError(f'{name}: invalid report')
    record = records[0]
    if record['puzzles'] != 1500 or (name == 'gecode_dibs' and
                                    record['root_matches'] != 1500):
        raise ValueError(f'{name}: incomplete or mismatched root guidance')
    return {'solver': name, 'puzzles': record['puzzles'],
            'work_ms': record['worker_ms'], 'nodes': record['nodes'],
            'inference_ms': record['inference_ms']}
