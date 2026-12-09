"""Solve Sudoku puzzles with batched DiBS value ordering in Choco."""

from __future__ import annotations

import argparse
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .branch_model import BranchTraceModel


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="One 81-digit puzzle per line, optionally followed by a tab and solution")
    parser.add_argument("--output", type=Path, required=True, help="Output CSV file")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--choco-jar", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--lcg", action="store_true")
    parser.add_argument("--pregate", type=Path,
                        help="Optional puzzle gate weights in the DiBS text format")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    for path in (args.input, args.checkpoint, args.choco_jar, args.pregate):
        if path is not None and not path.is_file():
            parser.error(f"File not found: {path}")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model = BranchTraceModel(**checkpoint.get("architecture", {})).to(device).eval()
    model.load_state_dict(checkpoint["model"])

    source = Path(__file__).with_name("ChocoBatchRoot.java")
    lcg = ["-Ddibs.lcg=true"] if args.lcg else []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="dibs-choco-", dir=args.output.parent) as folder:
        result = Path(folder) / "solutions.csv"
        jar = str(args.choco_jar.resolve())
        command = ["java", *lcg, "-cp", jar, str(source),
                   str(args.input), str(result), str(args.batch_size)]
        if args.pregate is not None:
            command.append(f"pre:{args.pregate}")
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
            assert worker.stdin is not None and worker.stdout is not None
            try:
                with torch.inference_mode():
                    while True:
                        count = struct.unpack(">I", read_exact(worker.stdout, 4))[0]
                        if count == 0:
                            break
                        if count > args.batch_size:
                            raise ValueError("Worker exceeded batch size")
                        batch = read_exact(worker.stdout, count * RECORD_BYTES)
                        puzzle, grid, domains, cells, digits, valid = decode_batch(batch, count)
                        k = int(valid.sum(axis=1).max())
                        scores, _ = model.score(
                            torch.from_numpy(grid).to(device),
                            torch.from_numpy(domains).to(device),
                            torch.from_numpy(cells).to(device),
                            torch.from_numpy(digits[:, :k]).to(device),
                            clues=torch.from_numpy(puzzle != 0).to(device),
                        )
                        costs = scores.cpu().numpy()
                        costs[~valid[:, :k]] = np.inf
                        preferred = digits[np.arange(count), costs.argmin(axis=1)]
                        worker.stdin.write(preferred.astype(np.uint8).tobytes())
                        worker.stdin.flush()
                worker.stdin.close()
                if worker.wait() != 0:
                    raise RuntimeError("Choco worker failed")
            finally:
                if worker.poll() is None:
                    worker.kill()
                    worker.wait()
        result.rename(args.output)


if __name__ == "__main__":
    main()
