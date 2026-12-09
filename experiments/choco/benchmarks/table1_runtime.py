"""Shared runtime helpers for Table 1."""

from __future__ import annotations

import sys
import hashlib
import subprocess
from pathlib import Path

from . import bench_java_solvers as java

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'experiments/choco/results/unified_search_db_20261027'
CHECKPOINT = BASE / 'medium_search_high_student/best.pt'
PREGATE = ROOT / 'experiments/choco/results/forum1905_branch_trace_20261026/pregate.weights'
PYTHON = Path(sys.executable)
def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def gpu_uuid(index: int) -> str:
    return subprocess.check_output(
        ['nvidia-smi', '-i', str(index), '--query-gpu=uuid', '--format=csv,noheader'],
        text=True).strip()


def assert_gpu_idle(uuid: str) -> None:
    output = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'],
        text=True)
    if any(line.startswith(uuid + ',') for line in output.splitlines()):
        raise RuntimeError(f'GPU {uuid} is occupied')


def run_native_choco(name: str, folder: Path) -> dict:
    java.OUT = folder
    run = {"choco": java.run_choco, "choco_lcg": java.run_choco_lcg}[name]
    return run()
