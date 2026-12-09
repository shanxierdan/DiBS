"""Train a solution-score head on a frozen root-Q encoder for one-call reuse."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .branch_model import BranchTraceModel
from .train_branch_model import Traces


def make_completion_head() -> nn.Module:
    return nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1))


class CompletionRows(Dataset):
    def __init__(self, directory: Path, max_states: int):
        self.roots = Traces(directory, max_states)

    def __len__(self):
        return len(self.roots)

    def __getitem__(self, index):
        grid, domains, clue, *_ = self.roots[index]
        solution = self.roots.samples[index]['actions'][0]['solutions']
        target = torch.tensor([int(c) - 1 for c in solution], dtype=torch.long)
        return grid, domains, clue, target


@torch.no_grad()
def validate(encoder: BranchTraceModel, head: nn.Module,
             loader: DataLoader, device: torch.device):
    head.eval()
    correct = total = 0
    loss_sum = 0.0
    for grid, domains, clues, target in loader:
        grid, domains, clues, target = (
            x.to(device, non_blocking=True) for x in (grid, domains, clues, target))
        scores = head(encoder.encode_candidates(grid, domains, clues)).squeeze(-1)
        scores = scores.masked_fill(~domains.bool(), -1e4)
        blank = grid.eq(0)
        loss_sum += F.cross_entropy(scores[blank], target[blank], reduction='sum').item()
        correct += (scores.argmax(-1)[blank] == target[blank]).sum().item()
        total += blank.sum().item()
    return {'blank_accuracy': correct / total, 'cross_entropy': loss_sum / total,
            'blank_cells': total}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda:4')
    p.add_argument('--epochs', type=int, default=4)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--max-train', type=int, default=50000)
    p.add_argument('--max-val', type=int, default=5000)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    encoder = BranchTraceModel().to(device).eval()
    encoder.load_state_dict(torch.load(args.checkpoint, map_location=device,
                                       weights_only=False)['model'])
    encoder.requires_grad_(False)
    head = make_completion_head().to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.01)
    train = DataLoader(CompletionRows(args.data / 'train', args.max_train),
                       batch_size=args.batch_size, shuffle=True, num_workers=2,
                       pin_memory=device.type == 'cuda')
    val = DataLoader(CompletionRows(args.data / 'val', args.max_val),
                     batch_size=args.batch_size, num_workers=2,
                     pin_memory=device.type == 'cuda')
    best = float('inf')
    metrics = []
    for epoch in range(args.epochs):
        head.train()
        for grid, domains, clues, target in train:
            grid, domains, clues, target = (
                x.to(device, non_blocking=True) for x in (grid, domains, clues, target))
            with torch.no_grad():
                encoded = encoder.encode_candidates(grid, domains, clues)
            scores = head(encoded).squeeze(-1).masked_fill(~domains.bool(), -1e4)
            blank = grid.eq(0)
            loss = F.cross_entropy(scores[blank], target[blank])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        record = {'epoch': epoch + 1, **validate(encoder, head, val, device)}
        metrics.append(record)
        (args.output / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
        if record['cross_entropy'] < best:
            best = record['cross_entropy']
            torch.save({'head': head.state_dict(), 'epoch': epoch + 1,
                        'validation': record}, args.output / 'best.pt')
        print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
