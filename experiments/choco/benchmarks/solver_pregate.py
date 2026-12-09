"""Reuse the frozen, cheap Choco puzzle-only gate for solver routing pilots."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from experiments.choco.constraint_diffusion.train_pregate import features

ROOT = Path(__file__).resolve().parents[3]
WEIGHTS = ROOT / 'experiments/choco/results/forum1905_branch_trace_20261026/pregate.json'
UNITS = np.asarray(
    [tuple(range(9*r, 9*r+9)) for r in range(9)] +
    [tuple(9*r+c for r in range(9)) for c in range(9)] +
    [tuple(9*(3*br+dr)+3*bc+dc for dr in range(3) for dc in range(3))
     for br in range(3) for bc in range(3)], dtype=np.intp)
ROW = np.repeat(np.arange(9), 9)
COL = np.tile(np.arange(9), 9)
BOX = 3 * (ROW // 3) + COL // 3
BIT_COUNT = np.asarray([i.bit_count() for i in range(1024)], dtype=np.uint8)


class PuzzleGate:
    def __init__(self, threshold: float):
        if not 0 < threshold < 1: raise ValueError('Gate threshold must be in (0,1)')
        self.threshold = math.log(threshold / (1 - threshold))
        data = json.loads(WEIGHTS.read_text())
        self.mean = data['mean']
        self.scale = data['scale']
        self.coef = data['coefficient']
        self.intercept = data['intercept']

    def query(self, puzzle: str) -> bool:
        values = features(puzzle)
        logit = self.intercept + sum(w * (v - mean) / scale
                                      for v, mean, scale, w in
                                      zip(values, self.mean, self.scale, self.coef))
        return logit >= self.threshold

    def batch_mask(self, puzzles: list[str] | np.ndarray) -> np.ndarray:
        """Same 16 features, computed for a batch without per-puzzle Python loops."""
        if isinstance(puzzles, np.ndarray):
            digits = puzzles.astype(np.uint8, copy=False)
        else:
            digits = np.frombuffer(''.join(puzzles).encode('ascii'), dtype=np.uint8)
            digits = digits.reshape(len(puzzles), 81) - 48
        given = digits != 0
        counts = given[:, UNITS].sum(2).astype(np.float64)
        bits = np.where(given, 1 << digits.astype(np.uint16), 0).astype(np.uint16)
        occupied = np.bitwise_or.reduce(bits[:, UNITS], axis=2)
        union = occupied[:, ROW] | occupied[:, 9 + COL] | occupied[:, 18 + BOX]
        size = np.where(given, 0, 9 - BIT_COUNT[union])
        parts = [given.sum(1)]
        for start in (0, 9, 18):
            section = counts[:, start:start+9]
            parts.extend((section.min(1), section.max(1), (section*section).sum(1)))
        parts.extend((size.sum(1), (size*size).sum(1)))
        parts.extend(((size == k).sum(1) for k in (1, 2, 3)))
        parts.append((size >= 4).sum(1))
        values = np.stack(parts, axis=1)
        logit = self.intercept + ((values - self.mean) / self.scale) @ self.coef
        return logit >= self.threshold
