"""Shared categorical transition forecasts. No cross-role equality tests."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import Tensor, nn


def patterns(history: Tensor, start: Tensor, size: int) -> Tensor:
    """Count the eight joint match patterns for each possible report and outcome.

    Only the starting state is known now. The other two axes enumerate
    hypothetical symbols. Equal indices on different axes have no meaning.
    """
    batch, length, _ = history.shape
    past, report, after = history.unbind(-1)
    key = (past.eq(start[:, None]).long() * size + report) * size + after
    counts = torch.zeros(batch, 2 * size * size, device=history.device)
    counts.scatter_add_(1, key, counts.new_ones(batch, length))
    grid = counts.view(batch, 2, size, size)
    by_report = grid.sum(3, keepdim=True)
    by_after = grid.sum(2, keepdim=True)
    neither = by_report.sum(2, keepdim=True) - by_report - by_after + grid
    bins = torch.stack((neither, by_after - grid, by_report - grid, grid), dim=-1)
    return bins.permute(0, 2, 3, 1, 4).flatten(3).log1p()


def pool(rows: Tensor) -> Tensor:
    return torch.cat((rows.mean(-2), rows.amax(-2)), dim=-1)


class TransitionReader(nn.Module):
    """Learn how to interpret a reading and anticipate its usefulness."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(8, 32), nn.SiLU(), nn.Linear(32, 24), nn.SiLU()
        )
        self.forecast = nn.Linear(24, 1)
        self.group = nn.Sequential(nn.Linear(48, 24), nn.SiLU())
        self.attend = nn.Sequential(nn.Linear(48, 16), nn.SiLU(), nn.Linear(16, 1))

    def encode(self, history: Tensor, start: Tensor, size: int) -> Tensor:
        return self.embed(patterns(history, start, size))

    def value(self, memory: Tensor) -> Tensor:
        """No current reading or outcome enters the source selection."""
        return self.attend(pool(self.group(pool(memory.detach())))).squeeze(-1)

    def predict(self, memory: Tensor, reading: Tensor) -> Tensor:
        selected = memory[torch.arange(len(memory)), reading]
        return self.forecast(selected).squeeze(-1)

    def save(self, path: Path) -> None:
        with path.open("x") as out:
            json.dump(
                {k: v.tolist() for k, v in self.state_dict().items()},
                out,
                allow_nan=False,
                separators=(",", ":"),
            )
            out.write("\n")

    @classmethod
    def load(cls, path: Path) -> TransitionReader:
        model = cls()
        model.load_state_dict(
            {k: torch.tensor(v) for k, v in json.loads(path.read_text()).items()}
        )
        return model.eval().requires_grad_(False)
