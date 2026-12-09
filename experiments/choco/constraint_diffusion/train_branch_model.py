"""Train direct-Q and trace-denoising policies from exact Choco replays."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .branch_model import BranchTraceModel, corrupt_trace, trace_bins


class Traces(Dataset):
    def __init__(self, directory: Path, max_states: int = -1):
        samples = []
        for chunk in sorted(directory.glob('*.csv')):
            with chunk.open(newline='', encoding='utf-8') as handle:
                for row in csv.DictReader(handle):
                    if not samples or samples[-1]['id'] != row['puzzle_id']:
                        if max_states >= 0 and len(samples) >= max_states:
                            break
                        samples.append({'id': row['puzzle_id'], 'state': row['state'],
                                        'puzzle': row['quizzes'], 'domains': row['full_domains'],
                                        'cell': int(row['cell']), 'actions': []})
                    samples[-1]['actions'].append(row)
            if max_states >= 0 and len(samples) >= max_states:
                break
        if not samples:
            raise ValueError(f'No trace data in {directory}')
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        row = self.samples[index]
        state = np.frombuffer(row['state'].encode(), dtype=np.uint8).astype(np.int16) - 48
        clue = np.frombuffer(row['puzzle'].encode(), dtype=np.uint8) != 48
        codes = np.frombuffer(row['domains'].encode(), dtype=np.uint8).reshape(81, 2).astype(np.int16) - 65
        masks = (codes[:, 0] << 5) | codes[:, 1]
        domains = ((masks[:, None] >> np.arange(1, 10)) & 1).astype(np.uint8)
        if domains.sum(1).min() < 1 or not np.all(domains[state > 0, state[state > 0] - 1]):
            raise ValueError('Invalid exact-domain signature')
        actions = row['actions']
        k = len(actions)
        if not 1 <= k <= 9:
            raise ValueError('Invalid action count')
        digits = np.ones(9, dtype=np.int16) * int(actions[0]['digit'])
        costs = np.zeros(9, dtype=np.float32)
        sat = np.zeros(9, dtype=np.float32)
        visits = np.zeros((9, 81), dtype=np.int16)
        for i, action in enumerate(actions):
            digits[i] = int(action['digit'])
            costs[i] = int(action['q_nodes'])
            sat[i] = int(action['child_sat'])
            visits[i] = np.fromstring(action['visits'], dtype=np.int16, sep=';')
            if len(action['visits'].split(';')) != 81:
                raise ValueError('Invalid visit map')
        valid = np.arange(9) < k
        if len(set(digits[:k])) != k or sat[:k].sum() != 1:
            raise ValueError('Invalid candidate labels')
        return (torch.from_numpy(state.astype(np.int64)), torch.from_numpy(domains),
                torch.from_numpy(clue), torch.tensor(row['cell']), torch.from_numpy(digits.astype(np.int64)),
                torch.from_numpy(costs), torch.from_numpy(sat), torch.from_numpy(visits.astype(np.int64)),
                torch.from_numpy(valid))


def collate_actions(rows):
    """Only pad candidates to the largest domain in this GPU batch."""
    batch = tuple(torch.stack(items) for items in zip(*rows))
    k = int(batch[-1].sum(1).max())
    return (*batch[:4], batch[4][:, :k], batch[5][:, :k],
            batch[6][:, :k], batch[7][:, :k], batch[8][:, :k])


def batch_loss(model: BranchTraceModel, batch: tuple[Tensor, ...],
               mode: str, device: torch.device):
    grid, domains, clue, cell, digits, costs, sat, visits, valid = (
        x.to(device, non_blocking=True) for x in batch)
    target = trace_bins(visits)
    masked = torch.full_like(target, 5)
    t_full = torch.ones_like(costs)
    trace_logits, pred_cost, pred_sat = model(grid, domains, cell, digits,
                                              masked, t_full, clue)
    q = costs.log1p()
    q_loss = F.smooth_l1_loss(pred_cost[valid], q[valid])
    sat_loss = F.binary_cross_entropy_with_logits(pred_sat[valid], sat[valid])
    delta = q[:, :, None] - q[:, None, :]
    pd = pred_cost[:, :, None] - pred_cost[:, None, :]
    pair = valid[:, :, None] & valid[:, None, :] & delta.ne(0)
    ranking = (F.softplus(-pd[pair] * delta[pair].sign())
               * delta[pair].abs().clamp(max=2)).mean() if pair.any() else q_loss * 0
    if mode == 'trace':
        noisy, t = corrupt_trace(target)
        partial_logits, _, _ = model(grid, domains, cell, digits, noisy, t, clue)
        trace_loss = 0.5 * (
            F.cross_entropy(trace_logits[valid].reshape(-1, 5), target[valid].reshape(-1))
            + F.cross_entropy(partial_logits[valid].reshape(-1, 5), target[valid].reshape(-1)))
    else:
        trace_loss = q_loss * 0
    loss = q_loss + 0.25 * ranking + 0.2 * sat_loss + 0.5 * trace_loss
    return loss, (q_loss.detach(), ranking.detach(), sat_loss.detach(), trace_loss.detach())


@torch.no_grad()
def evaluate(model: BranchTraceModel, loader: DataLoader, device: torch.device,
             steps: int):
    model.eval()
    count = total = oracle = correct = 0
    for batch in loader:
        grid, domains, clue, cell, digits, costs, sat, _, valid = (
            x.to(device, non_blocking=True) for x in batch)
        pred, _ = model.score(grid, domains, cell, digits, steps, clue)
        selected = pred.masked_fill(~valid, float('inf')).argmin(1)
        actual = costs.gather(1, selected[:, None]).squeeze(1)
        count += len(actual)
        total += actual.sum().item()
        oracle += costs.masked_fill(~valid, float('inf')).min(1).values.sum().item()
        correct += sat.gather(1, selected[:, None]).sum().item()
    return {'mean_q_nodes': total / count, 'oracle_q_nodes': oracle / count,
            'solution_first_rate': correct / count, 'states': count}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=('direct', 'trace'), required=True)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--max-train', type=int, default=-1)
    parser.add_argument('--max-val', type=int, default=-1)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    args.output.mkdir(parents=True, exist_ok=True)
    train = Traces(args.data / 'train', args.max_train)
    val = Traces(args.data / 'val', args.max_val)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True,
                              num_workers=2, pin_memory=device.type == 'cuda',
                              collate_fn=collate_actions)
    val_loader = DataLoader(val, batch_size=args.batch_size, num_workers=2,
                            pin_memory=device.type == 'cuda', collate_fn=collate_actions)
    model = BranchTraceModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    best = float('inf')
    log_path = args.output / 'metrics.jsonl'
    start = 0
    checkpoint = args.output / 'last.pt'
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        start = saved['epoch'] + 1
        best = saved['best']
    print(json.dumps({'train_states': len(train), 'val_states': len(val),
                      'parameters': sum(x.numel() for x in model.parameters()),
                      'mode': args.mode, 'resume_epoch': start}), flush=True)
    for epoch in range(start, args.epochs):
        model.train()
        losses = np.zeros(5)
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss, parts = batch_loss(model, batch, args.mode, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses += np.array([loss.item(), *(x.item() for x in parts)])
        metrics = evaluate(model, val_loader, device, 1)
        metrics.update(epoch=epoch, loss=(losses / len(train_loader)).round(5).tolist())
        with log_path.open('a') as sink:
            sink.write(json.dumps(metrics) + '\n')
        payload = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                   'epoch': epoch, 'best': min(best, metrics['mean_q_nodes']),
                   'args': vars(args)}
        torch.save(payload, checkpoint)
        if metrics['mean_q_nodes'] < best:
            best = metrics['mean_q_nodes']
            torch.save(payload, args.output / 'best.pt')
        print(json.dumps(metrics), flush=True)


if __name__ == '__main__':
    main()
