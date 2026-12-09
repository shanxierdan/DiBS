"""Run Chuffed's native FlatZinc warm-start sequence from ranked DiBS hints."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

from experiments.choco.benchmarks.bench_batch_flatzinc import FZN, BINARIES, SOLUTION, MARKER, TIMER


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--multi-advice', type=Path)
    p.add_argument('--top-k', type=int, default=0)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    entries = [line.split('\t') for line in args.input.read_text().splitlines()]
    if args.top_k and not args.multi_advice: raise ValueError('Missing advice')
    advice = ([json.loads(line) for line in args.multi_advice.read_text().splitlines()]
              if args.multi_advice else None)
    if advice is not None and len(advice) != len(entries): raise ValueError('Advice length')
    prep_start = time.perf_counter()
    paths = []
    applied = 0
    for i, (puzzle, _) in enumerate(entries):
        source = FZN / 'chuffed' / f'{i:04d}.fzn'
        if not args.top_k or not advice[i]:
            paths.append(source)
            continue
        hints = advice[i][:args.top_k]
        for item in hints:
            if puzzle[item['cell']] != '0': raise ValueError('Hint on clue')
        names = [f"X_INTRODUCED_{item['cell']}_" for item in hints]
        values = [str(item['digit']) for item in hints]
        raw = source.read_text()
        if any(not re.search(rf'\bvar 1\.\.9: {name};', raw) for name in names):
            raise ValueError(f'FlatZinc cell mapping mismatch at {i}')
        annotation = f"solve :: warm_start_int([{','.join(names)}], [{','.join(values)}]) satisfy;"
        changed = re.sub(r'solve\s+satisfy;', annotation, raw, count=1)
        if changed == raw: raise ValueError(f'Missing solve declaration at {i}')
        target = args.output / f'{i:04d}.fzn'
        target.write_text(changed)
        paths.append(target)
        applied += len(hints)
    manifest = args.output / 'manifest.txt'
    manifest.write_text('\n'.join(map(str, paths)) + '\n')
    prep_ms = 1000 * (time.perf_counter() - prep_start)
    result = subprocess.run([str(BINARIES['chuffed']), '--dibs-batch', str(manifest)],
                            capture_output=True, text=True, timeout=max(60, len(entries)), check=True)
    (args.output / 'stdout.log').write_text(result.stdout)
    (args.output / 'stderr.log').write_text(result.stderr)
    solutions = [''.join(part.strip() for part in value.split(','))
                 for value in SOLUTION.findall(result.stdout)]
    markers = [int(value) for value in MARKER.findall(result.stdout)]
    if len(solutions) != len(entries) or markers != list(range(len(entries))):
        raise ValueError('Missing Chuffed solutions')
    if any(actual != expected for actual, (_, expected) in zip(solutions, entries)):
        raise ValueError('Wrong Chuffed solution')
    match = TIMER.search(result.stderr)
    if not match or int(match[1]) != len(entries): raise ValueError('Missing batch timer')
    report = {'puzzles': len(entries), 'top_k': args.top_k, 'hints': applied,
              'work_ms': float(match[2]), 'prep_ms': round(prep_ms, 3),
              'prep_and_work_ms': round(prep_ms + float(match[2]), 3)}
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__': main()
