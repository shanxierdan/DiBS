"""Action-conditioned denoising of Choco search traces.

One state encoder is shared by all candidate digits. A masked discrete trace
is refined on-device; a direct-cost ablation uses the same encoder and heads.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F

def _houses() -> tuple[Tensor, Tensor]:
    cells = []
    for kind in range(3):
        for unit in range(9):
            if kind == 0:
                cells.append([9 * unit + j for j in range(9)])
            elif kind == 1:
                cells.append([9 * j + unit for j in range(9)])
            else:
                row, col = 3 * (unit // 3), 3 * (unit % 3)
                cells.append([9 * (row + j // 3) + col + j % 3 for j in range(9)])
    house_cells = torch.tensor(cells, dtype=torch.long)
    cell_houses = torch.empty(81, 3, dtype=torch.long)
    for house, indices in enumerate(cells):
        for cell in indices:
            cell_houses[cell, house // 9] = house
    return house_cells, cell_houses


class FactorBlock(nn.Module):
    """Messages along cell-digit and house-digit factors with shared weights."""

    def __init__(self, width: int):
        super().__init__()
        self.house = nn.Sequential(nn.Linear(width * 2, width), nn.SiLU(),
                                   nn.Linear(width, width))
        self.cell = nn.Sequential(nn.Linear(width * 2, width), nn.SiLU(),
                                  nn.Linear(width, width))
        self.update = nn.Sequential(nn.Linear(width * 5, width * 2), nn.SiLU(),
                                    nn.Linear(width * 2, width))
        self.norm = nn.LayerNorm(width)

    def forward(self, h: Tensor, house_cells: Tensor,
                cell_houses: Tensor) -> Tensor:
        # h: [B, 81, 9, D]. The same computation applies to every digit.
        cell_mean = h.mean(dim=2, keepdim=True).expand_as(h)
        house_mean = h[:, house_cells].mean(dim=2)  # [B, 27, 9, D]
        house_mean = self.house(torch.cat((house_mean, house_mean.mean(
            dim=2, keepdim=True).expand_as(house_mean)), dim=-1))
        incoming = house_mean[:, cell_houses]  # [B, 81, 3, 9, D]
        row, col, box = incoming.unbind(dim=2)
        cell_msg = self.cell(torch.cat((h, cell_mean), dim=-1))
        delta = self.update(torch.cat((h, cell_msg, row, col, box), dim=-1))
        return self.norm(h + delta)


def local_domains(grid: Tensor) -> Tensor:
    """Candidate masks from assigned digits and Sudoku houses only, without CP propagation."""
    fixed = F.one_hot(grid.long(), 10)[..., 1:].bool()
    b = grid.shape[0]
    cells = fixed.reshape(b, 9, 9, 9)
    row = cells.any(2)[:, :, None, :].expand(-1, -1, 9, -1)
    col = cells.any(1)[:, None, :, :].expand(-1, 9, -1, -1)
    boxes = cells.reshape(b, 3, 3, 3, 3, 9).any((2, 4))
    box = boxes[:, :, None, :, None, :].expand(-1, -1, 3, -1, 3, -1)
    legal = ~(row | col | box.reshape(b, 9, 9, 9)).reshape(b, 81, 9)
    return torch.where(grid[..., None].ne(0), fixed, legal).to(torch.uint8)


class SpatialBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.update = nn.Sequential(nn.Linear(width * 5, width * 2), nn.SiLU(),
                                    nn.Linear(width * 2, width))
        self.norm = nn.LayerNorm(width)

    def forward(self, h: Tensor) -> Tensor:
        b, _, d = h.shape
        row = h.reshape(b, 9, 9, d).mean(2).repeat_interleave(9, 1)
        col = h.reshape(b, 9, 9, d).mean(1)[:, None].expand(-1, 9, -1, -1).reshape(b, 81, d)
        box = h.reshape(b, 3, 3, 3, 3, d).mean((2, 4))
        box = box[:, :, None, :, None].expand(-1, -1, 3, -1, 3, -1).reshape(b, 81, d)
        glob = h.mean(1, keepdim=True).expand_as(h)
        return self.norm(h + self.update(torch.cat((h, row, col, box, glob), -1)))


class BranchTraceModel(nn.Module):
    def __init__(self, width: int = 64, state_blocks: int = 3,
                 trace_blocks: int = 3):
        super().__init__()
        houses, cell_houses = _houses()
        self.register_buffer('houses', houses, persistent=False)
        self.register_buffer('cell_houses', cell_houses, persistent=False)
        # legal, fixed digit, original clue, target variable, target value
        self.state_input = nn.Linear(3, width)
        self.state_blocks = nn.ModuleList(FactorBlock(width) for _ in range(state_blocks))
        # encoded cell, action-cell, action-digit, noisy trace bin (5 + MASK), t
        self.trace_input = nn.Linear(width + 2 + 6 + 1, width)
        self.trace_blocks = nn.ModuleList(SpatialBlock(width) for _ in range(trace_blocks))
        self.trace_head = nn.Linear(width, 5)
        self.cost_head = nn.Sequential(nn.Linear(width * 2, width), nn.SiLU(), nn.Linear(width, 1))
        self.sat_head = nn.Sequential(nn.Linear(width * 2, width), nn.SiLU(), nn.Linear(width, 1))

    def encode_candidates(self, grid: Tensor, domains: Tensor,
                          clues: Tensor | None = None) -> Tensor:
        if clues is None:
            clues = grid.ne(0)
        fixed = F.one_hot(grid.long(), 10)[..., 1:].to(domains.dtype)
        features = torch.stack((domains.float(), fixed, clues[..., None].expand_as(fixed).float()), -1)
        h = self.state_input(features)
        for block in self.state_blocks:
            h = block(h, self.houses, self.cell_houses)
        return h

    def encode(self, grid: Tensor, domains: Tensor, clues: Tensor | None = None) -> Tensor:
        return self.encode_candidates(grid, domains, clues).mean(2)

    def _hidden(self, grid: Tensor, domains: Tensor, cell: Tensor, digits: Tensor,
                noisy_trace: Tensor, t: Tensor, clues: Tensor | None = None,
                state: Tensor | None = None):
        # grid [B,81], domains [B,81,9], digits/noisy_trace [B,K]/[B,K,81].
        b, k = digits.shape
        if state is None:
            state = self.encode(grid, domains, clues)
        action_cell = F.one_hot(cell.long(), 81).float()[:, None].expand(-1, k, -1)
        # Action digit is encoded through its cell-digit state features. This
        # preserves digit permutation equivariance without learned digit IDs.
        digit_features = domains.transpose(1, 2).gather(
            1, (digits.long() - 1).clamp_min(0)[..., None].expand(-1, -1, 81))
        noisy = F.one_hot(noisy_trace.long(), 6).float()
        time = t.float()[:, :, None, None].expand(-1, -1, 81, 1)
        features = torch.cat((state[:, None].expand(-1, k, -1, -1),
                              action_cell[..., None], digit_features[..., None],
                              noisy, time), -1)
        h = self.trace_input(features).reshape(b * k, 81, -1)
        for block in self.trace_blocks:
            h = block(h)
        h = h.reshape(b, k, 81, -1)
        action_repr = h.gather(2, cell[:, None, None, None].expand(-1, k, 1, h.shape[-1])).squeeze(2)
        global_repr = h.mean(2)
        summary = torch.cat((action_repr, global_repr), -1)
        return h, summary

    def forward(self, grid: Tensor, domains: Tensor, cell: Tensor, digits: Tensor,
                noisy_trace: Tensor, t: Tensor, clues: Tensor | None = None):
        h, summary = self._hidden(grid, domains, cell, digits, noisy_trace, t, clues)
        trace_logits = self.trace_head(h)
        return trace_logits, self.cost_head(summary).squeeze(-1), self.sat_head(summary).squeeze(-1)

    @torch.no_grad()
    def score(self, grid: Tensor, domains: Tensor, cell: Tensor, digits: Tensor,
              steps: int = 1, clues: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
        """Batch every candidate and keep all denoising iterations on-device."""
        if steps not in range(1, 9):
            raise ValueError('Supported inference steps: 1 through 8')
        b, k = digits.shape
        trace = torch.full((b, k, 81), 5, device=grid.device, dtype=torch.long)
        for step in range(steps):
            t = torch.full((b, k), (steps - step) / steps, device=grid.device)
            if step + 1 == steps:
                _, summary = self._hidden(grid, domains, cell, digits, trace, t, clues)
                return self.cost_head(summary).squeeze(-1), None
            logits, _, _ = self(grid, domains, cell, digits, trace, t, clues)
            if step + 1 < steps:
                trace = logits.argmax(-1)
        raise AssertionError('unreachable')

    @torch.no_grad()
    def score_with_completion(self, grid: Tensor, domains: Tensor, cell: Tensor,
                              digits: Tensor, completion_head: nn.Module,
                              clues: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """One state encoding yields root Q costs and cached scores for all cells."""
        b, k = digits.shape
        candidate_state = self.encode_candidates(grid, domains, clues)
        completion = completion_head(candidate_state).squeeze(-1)
        trace = torch.full((b, k, 81), 5, device=grid.device, dtype=torch.long)
        t = torch.ones((b, k), device=grid.device)
        _, summary = self._hidden(grid, domains, cell, digits, trace, t,
                                  state=candidate_state.mean(2))
        return self.cost_head(summary).squeeze(-1), completion


def trace_bins(visits: Tensor) -> Tensor:
    """0, 1, 2-3, 4-7, 8+ variable-choice visits."""
    return torch.where(visits == 0, 0, torch.where(visits == 1, 1,
           torch.where(visits < 4, 2, torch.where(visits < 8, 3, 4)))).long()


def corrupt_trace(clean: Tensor) -> tuple[Tensor, Tensor]:
    b, k, _ = clean.shape
    t = torch.rand((b, 1), device=clean.device) * 0.9 + 0.1
    # Inference starts fully masked. Show that exact state often during training.
    t = torch.where(torch.rand((b, 1), device=clean.device) < 0.5,
                    torch.ones_like(t), t).expand(-1, k)
    mask = torch.rand(clean.shape, device=clean.device) < t[..., None]
    replacement = torch.randint(0, 5, clean.shape, device=clean.device)
    noisy = torch.where(mask, 5, clean)
    wrong = (torch.rand(clean.shape, device=clean.device) < 0.1 * t[..., None]) & ~mask
    noisy = torch.where(wrong, replacement, noisy)
    return noisy, t
