"""Small, symbol-equivariant denoiser conditioned on a Sudoku solver state.

This module defines an architecture, not a trained checkpoint. Digits use
1..9; zero denotes an unassigned or masked cell. `domains[b, i, d]` is the
exact solver domain for digit d+1 at cell i, including singleton domains.
"""

from __future__ import annotations

from dataclasses import dataclass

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


@dataclass
class DenoiserOutput:
    # These are conditional scores, not certified probabilities of a solution.
    completion_logits: Tensor  # [batch, 81, 9]
    branch_cost: Tensor        # [batch, 81, 9], log(1 + estimated nodes)
    satisfiable_logit: Tensor  # [batch], conditional on the solver state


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


class ConstraintDiffusion(nn.Module):
    """A domain-aware diffusion policy for one batched solver snapshot.

    The candidate axis is permutation equivariant: relabeling digits in all
    inputs relabels all nine output channels. No digit embedding is used.
    """

    def __init__(self, width: int = 96, blocks: int = 4):
        super().__init__()
        if width < 8 or blocks < 1:
            raise ValueError("width must be >= 8 and blocks must be positive")
        house_cells, cell_houses = _houses()
        self.register_buffer("house_cells", house_cells, persistent=False)
        self.register_buffer("cell_houses", cell_houses, persistent=False)
        # legal, fixed-value, proposed-value, blank, clue, t, sin(t), cos(t)
        self.input = nn.Linear(8, width)
        self.blocks = nn.ModuleList(FactorBlock(width) for _ in range(blocks))
        self.completion = nn.Linear(width, 1)
        self.cost = nn.Linear(width, 1)
        self.satisfiable = nn.Sequential(nn.Linear(width, width), nn.SiLU(),
                                         nn.Linear(width, 1))

    def forward(self, grid: Tensor, domains: Tensor, proposal: Tensor,
                t: Tensor, clue: Tensor | None = None) -> DenoiserOutput:
        if grid.ndim != 2 or grid.shape[1] != 81:
            raise ValueError("grid must have shape [batch, 81]")
        if domains.shape != (*grid.shape, 9) or proposal.shape != grid.shape:
            raise ValueError("domains or proposal have an invalid shape")
        if t.shape != (grid.shape[0],):
            raise ValueError("t must have shape [batch]")
        if clue is None:
            clue = grid.ne(0)
        if clue.shape != grid.shape:
            raise ValueError("clue must have shape [batch, 81]")
        if not bool(domains.any(dim=-1).all()):
            raise ValueError("every cell needs a nonempty domain")
        if not bool(((grid >= 0) & (grid <= 9) & (proposal >= 0)
                     & (proposal <= 9)).all()):
            raise ValueError("grid and proposal must contain digits 0..9")
        fixed = F.one_hot(grid.long(), 10)[..., 1:].float()
        proposed = F.one_hot(proposal.long(), 10)[..., 1:].float()
        t = t.to(device=grid.device, dtype=torch.float32).view(-1, 1, 1)
        t = t.expand(-1, 81, 9)
        features = torch.stack((domains.float(), fixed, proposed,
                                grid.eq(0).unsqueeze(-1).expand_as(fixed).float(),
                                clue.unsqueeze(-1).expand_as(fixed).float(), t,
                                torch.sin(6.283185307179586 * t),
                                torch.cos(6.283185307179586 * t)), dim=-1)
        h = self.input(features)
        for block in self.blocks:
            h = block(h, self.house_cells, self.cell_houses)
        completion = self.completion(h).squeeze(-1)
        completion = completion.masked_fill(~domains.bool(), -1e4)
        cost = self.cost(h).squeeze(-1)
        # Feasibility must be trained on both satisfiable and unsatisfiable
        # solver states. It cannot be inferred from a solution target alone.
        satisfiable = self.satisfiable(h.mean(dim=(1, 2))).squeeze(-1)
        return DenoiserOutput(completion, cost, satisfiable)


def denoising_loss(output: DenoiserOutput, solution: Tensor,
                   grid: Tensor, satisfiable: Tensor) -> Tensor:
    """Completion CE applies only to states certified to have a solution."""
    if solution.shape != grid.shape or satisfiable.shape != (grid.shape[0],):
        raise ValueError("invalid label shape")
    ce_rows = satisfiable.bool().unsqueeze(-1) & grid.eq(0)
    if ce_rows.any():
        ce = F.cross_entropy(output.completion_logits[ce_rows],
                             solution[ce_rows].long() - 1)
    else:
        ce = output.completion_logits.sum() * 0
    sat = F.binary_cross_entropy_with_logits(output.satisfiable_logit,
                                              satisfiable.float())
    return ce + sat
