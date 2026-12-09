"""Train a cheap puzzle-only gate before constructing a Choco root snapshot."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

CHOCO = Path(__file__).resolve().parents[1]
Q = CHOCO / 'datasets/forum1905_root_q_55k_20261025'
GUIDED_VAL = CHOCO / 'results/forum1905_branch_trace_20261026/direct_1step/choco.csv'
OUT = CHOCO / 'results/forum1905_branch_trace_20261026/pregate.json'
NAMES = ('clues', 'min_row', 'max_row', 'row_sq', 'min_col', 'max_col',
         'col_sq', 'min_box', 'max_box', 'box_sq', 'candidate_sum',
         'candidate_sq', 'candidate_1', 'candidate_2', 'candidate_3',
         'candidate_4plus')


def features(puzzle: str) -> list[int]:
    given = [c != '0' for c in puzzle]
    units = [tuple(range(9 * r, 9 * r + 9)) for r in range(9)]
    units += [tuple(9 * r + c for r in range(9)) for c in range(9)]
    units += [tuple(9 * (3 * br + dr) + 3 * bc + dc
                    for dr in range(3) for dc in range(3))
              for br in range(3) for bc in range(3)]
    counts = [sum(given[i] for i in unit) for unit in units]
    occupied = [sum(1 << int(puzzle[i]) for i in unit if given[i]) for unit in units]
    sizes = []
    for i in range(81):
        if not given[i]:
            r, c = divmod(i, 9)
            box = 18 + 3 * (r // 3) + c // 3
            sizes.append(9 - (occupied[r] | occupied[9 + c] | occupied[box]).bit_count())
    return [sum(given), *(v for offset in (0, 9, 18)
                          for section in (counts[offset:offset + 9],)
                          for v in (min(section), max(section),
                                    sum(x * x for x in section))),
            sum(sizes), sum(x * x for x in sizes),
            *(sum(x == k for x in sizes) for k in (1, 2, 3)),
            sum(x >= 4 for x in sizes)]


def load(split: str):
    with (Q / f'{split}.csv').open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    x = np.asarray([features(row['quizzes']) for row in rows], dtype=np.float64)
    native = []
    for row in rows:
        first = min(int(d) for d in row['domain'])
        cost = {int(d): int(n) for d, n, _ in
                (part.split(':') for part in row['q_costs'].split(';'))}
        native.append(cost[first])
    return x, np.asarray(native)


def main():
    train, train_nodes = load('train')
    val, native = load('val')
    with GUIDED_VAL.open(newline='') as handle:
        guided = np.asarray([int(row['nodes']) for row in csv.DictReader(handle)])
    assert train.shape == (50000, len(NAMES))
    assert val.shape == (5000, len(NAMES))
    assert len(native) == len(guided)
    scaler = StandardScaler().fit(train)
    model = LogisticRegression(max_iter=1000).fit(
        scaler.transform(train), train_nodes >= 50)
    score = model.predict_proba(scaler.transform(val))[:, 1]
    options = []
    for threshold in np.arange(0, 1.001, 0.025):
        query = score >= threshold
        gain = int((native[query] - guided[query]).sum())
        options.append({'threshold': round(float(threshold), 3),
                        'queries': int(query.sum()),
                        'guided_nodes': int(native.sum() - gain),
                        'net_node_equivalents': gain - 3 * int(query.sum())})
    selected = max(options, key=lambda row: row['net_node_equivalents'])
    report = {'features': NAMES, 'mean': scaler.mean_.tolist(),
              'scale': scaler.scale_.tolist(),
              'coefficient': model.coef_[0].tolist(),
              'intercept': float(model.intercept_[0]),
              'probability_threshold': selected['threshold'],
              'native_hard_auc_val': float(roc_auc_score(native >= 50, score)),
              'native_val_nodes': int(native.sum()),
              'all_query_val_nodes': int(guided.sum()),
              'selected_val': selected, 'options': options}
    OUT.write_text(json.dumps(report, indent=2) + '\n')
    OUT.with_suffix('.weights').write_text('\n'.join([
        str(report['probability_threshold']), str(report['intercept']),
        ','.join(map(str, report['mean'])),
        ','.join(map(str, report['scale'])),
        ','.join(map(str, report['coefficient'])),
    ]) + '\n')
    print(json.dumps({key: report[key] for key in
                      ('native_hard_auc_val', 'selected_val')}, indent=2))


if __name__ == '__main__':
    main()
